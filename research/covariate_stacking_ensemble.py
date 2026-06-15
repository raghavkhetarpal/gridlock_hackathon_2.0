import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("COVARIATE SHIFT CORRECTION + STACKING PIPELINE")
print("=" * 80)

# ============================================================
# 1. Restore Best Stable Pipeline
# ============================================================
print("\n[1] Loading stable processed data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')

train_orig.columns = train_orig.columns.str.strip().str.lower().str.replace(' ', '_')
test_orig.columns = test_orig.columns.str.strip().str.lower().str.replace(' ', '_')
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

# Drop any experimental features added in previous failed runs
bad_feats = [
    'demand_lag_day48', 'geohash_time_mean_demand', 'geohash_hour_mean', 
    'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean',
    'geo_timestamp_mean', 'geo_timestamp_std', 'roadtype_timestamp_mean', 'timestamp_mean',
    'geo_l5_hour_mean', 'hour_mean', 'geo_hour_count', 'geo_l5_hour_count'
]
train_proc = train_proc.drop(columns=[c for c in bad_feats if c in train_proc.columns])
test_proc = test_proc.drop(columns=[c for c in bad_feats if c in test_proc.columns])

# Prepare splits
X_full = train_proc.drop(columns=['demand'])
y_full = train_proc['demand']
is_day48 = X_full['is_day_49'] == 0
is_day49 = X_full['is_day_49'] == 1

X_train_base = X_full[is_day48]
y_train_base = y_full[is_day48]
X_val_base = X_full[is_day49]
y_val_base = y_full[is_day49]

print(f"  Stable feature count: {X_full.shape[1] - 1} (excluding is_day_49)")

# ============================================================
# 2. Build Day48 vs Day49 Classifier
# ============================================================
print("\n[2] Building Covariate Shift Classifier (Day 48 vs Day 49)...")
X_clf = X_full.drop(columns=['is_day_49'])
y_clf = X_full['is_day_49']

clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1)
clf.fit(X_clf, y_clf)

probs_day48 = clf.predict_proba(X_clf[is_day48])[:, 1]

# ============================================================
# 3. Compute Sample Weights
# ============================================================
print("\n[3] Computing Sample Weights...")
weights = probs_day48.copy()
weights = weights / weights.mean()
weights = np.clip(weights, 0.25, 4.0)

print(f"  Min weight:  {weights.min():.4f}")
print(f"  Max weight:  {weights.max():.4f}")
print(f"  Mean weight: {weights.mean():.4f}")
percentiles = np.percentile(weights, [10, 25, 50, 75, 90])
print(f"  Percentiles (10, 25, 50, 75, 90): {percentiles.round(4)}")

# ============================================================
# 4. Train Weighted Base Models
# ============================================================
print("\n[4] Training Weighted Base Models (Day 48 -> Day 49)...")

X_tr_feat = X_train_base.drop(columns=['is_day_49'])
X_va_feat = X_val_base.drop(columns=['is_day_49'])

xgb_params = {
    'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6, 'subsample': 0.8,
    'colsample_bytree': 0.8, 'min_child_weight': 5, 'gamma': 0.1, 'reg_alpha': 0.1,
    'reg_lambda': 1.0, 'random_state': 42, 'n_jobs': -1, 'tree_method': 'hist',
    'early_stopping_rounds': 50
}
print("  >> Training Weighted XGBoost...")
xgb_model = xgb.XGBRegressor(**xgb_params)
xgb_model.fit(X_tr_feat, y_train_base, sample_weight=weights, 
              eval_set=[(X_va_feat, y_val_base)], verbose=100)
xgb_best_iter = getattr(xgb_model, 'best_iteration', 1000)
xgb_val_pred = np.clip(xgb_model.predict(X_va_feat), 0, 1)
xgb_r2 = r2_score(y_val_base, xgb_val_pred)

cat_params = {
    'iterations': 1000, 'learning_rate': 0.05, 'depth': 6, 'l2_leaf_reg': 3,
    'random_seed': 42, 'early_stopping_rounds': 50, 'verbose': 100
}
print("\n  >> Training Weighted CatBoost...")
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_tr_feat, y_train_base, sample_weight=weights, 
              eval_set=(X_va_feat, y_val_base))
cat_best_iter = cat_model.get_best_iteration()
cat_val_pred = np.clip(cat_model.predict(X_va_feat), 0, 1)
cat_r2 = r2_score(y_val_base, cat_val_pred)

print(f"\n  Weighted XGBoost R2:  {xgb_r2:.6f}")
print(f"  Weighted CatBoost R2: {cat_r2:.6f}")

# ============================================================
# 5. Generate Leakage-Safe OOF Predictions
# ============================================================
print("\n[5] Generating OOF Predictions (GroupKFold on geohash)...")
geohashes = train_orig.loc[train_orig['day'] == 48, 'geohash']
gkf = GroupKFold(n_splits=5)

xgb_oof = np.zeros(len(X_train_base))
cat_oof = np.zeros(len(X_train_base))

X_tr_values = X_tr_feat.values
y_tr_values = y_train_base.values

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_tr_values, y_tr_values, groups=geohashes)):
    X_f_tr, y_f_tr, w_f_tr = X_tr_values[tr_idx], y_tr_values[tr_idx], weights[tr_idx]
    X_f_va = X_tr_values[val_idx]
    
    xgb_oof_model = xgb.XGBRegressor(**{k: v for k, v in xgb_params.items() if k != 'early_stopping_rounds'})
    xgb_oof_model.set_params(n_estimators=xgb_best_iter)
    xgb_oof_model.fit(X_f_tr, y_f_tr, sample_weight=w_f_tr, verbose=0)
    xgb_oof[val_idx] = np.clip(xgb_oof_model.predict(X_f_va), 0, 1)
    
    cat_oof_model = CatBoostRegressor(**{k: v for k, v in cat_params.items() if k not in ['early_stopping_rounds', 'verbose']})
    cat_oof_model.set_params(iterations=cat_best_iter, verbose=False)
    cat_oof_model.fit(X_f_tr, y_f_tr, sample_weight=w_f_tr, verbose=False)
    cat_oof[val_idx] = np.clip(cat_oof_model.predict(X_f_va), 0, 1)
    
    print(f"    Fold {fold+1}/5 done.")

# ============================================================
# 6. Train Stacking Meta Model
# ============================================================
print("\n[6] Training Stacking Meta Model (Ridge)...")

def make_meta_df(xgb_p, cat_p, df_base):
    meta = pd.DataFrame({
        'xgb_pred': xgb_p,
        'cat_pred': cat_p,
        'diff_pred': np.abs(xgb_p - cat_p),
        'roadtype_Highway': df_base['roadtype_Highway'].values,
        'geohash_te': df_base['geohash_te'].values
    })
    return meta

X_meta_train = make_meta_df(xgb_oof, cat_oof, X_train_base)
meta_model = Ridge(alpha=1.0, random_state=42)
meta_model.fit(X_meta_train, y_train_base)

meta_train_pred = meta_model.predict(X_meta_train)
meta_train_r2 = r2_score(y_train_base, meta_train_pred)

print(f"  Meta-Model Train R2: {meta_train_r2:.6f}")
print("  Ridge Coefficients:")
meta_features = ['xgb_pred', 'cat_pred', 'diff_pred', 'roadtype_Highway', 'geohash_te']
for feat, coef in zip(meta_features, meta_model.coef_):
    print(f"    {feat:20s}: {coef:.6f}")
print(f"    Intercept           : {meta_model.intercept_:.6f}")

# ============================================================
# 7. Stacked Validation
# ============================================================
print("\n[7] Stacked Validation on Day 49...")
X_meta_val = make_meta_df(xgb_val_pred, cat_val_pred, X_val_base)
stacked_val_pred = np.clip(meta_model.predict(X_meta_val), 0, 1)
stacked_r2 = r2_score(y_val_base, stacked_val_pred)

print(f"  *** Stacked Validation R2: {stacked_r2:.6f} ***")
print(f"  Comparison vs 0.8475 baseline: {stacked_r2 - 0.8475:.6f}")

# ============================================================
# 8. Analyze Model Behavior
# ============================================================
print("\n[8] Model Behavior Analysis...")
corr = np.corrcoef(xgb_val_pred, cat_val_pred)[0, 1]
print(f"  1. XGB / CatBoost Correlation: {corr:.4f}")

abs_diff = np.abs(xgb_val_pred - cat_val_pred)
diff_idx = np.argsort(abs_diff)[::-1]
print(f"  2. Max Disagreement: {abs_diff[diff_idx[0]]:.4f} (Avg: {abs_diff.mean():.4f})")
print("  3. Ridge Coefficients printed above.")

rt_high_mask = X_val_base['roadtype_Highway'] == 1
r2_high = r2_score(y_val_base[rt_high_mask], stacked_val_pred[rt_high_mask])
r2_non_high = r2_score(y_val_base[~rt_high_mask], stacked_val_pred[~rt_high_mask])
print(f"  4. Performance by RoadType: Highway R2={r2_high:.4f}, Non-Highway R2={r2_non_high:.4f}")

# Print performance by hour
print("  5. Performance by hour:")
train_orig['hour'] = train_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)
hours = train_orig.loc[train_orig['day'] == 49, 'hour'].values
unique_hours = sorted(np.unique(hours))
for h in unique_hours:
    mask = hours == h
    h_r2 = r2_score(y_val_base[mask], stacked_val_pred[mask])
    print(f"     Hour {h:02d} R2: {h_r2:.4f}")

print(f"  6. Stacking lift vs Best Base: {stacked_r2 - max(xgb_r2, cat_r2):.6f}")

# ============================================================
# 9. Final Training
# ============================================================
print("\n[9] Final Training on FULL Day48 + Day49...")

# Full weights: Computed weights for Day48, 1.0 for Day49
full_weights = np.ones(len(X_full))
full_weights[is_day48.values] = weights

X_full_feat = X_full.drop(columns=['is_day_49'])
test_feat = test_proc.drop(columns=['is_day_49'], errors='ignore')

xgb_final_model = xgb.XGBRegressor(**{k: v for k, v in xgb_params.items() if k != 'early_stopping_rounds'})
xgb_final_model.set_params(n_estimators=xgb_best_iter)
xgb_final_model.fit(X_full_feat, y_full, sample_weight=full_weights, verbose=0)
xgb_test_pred = np.clip(xgb_final_model.predict(test_feat), 0, 1)

cat_final_model = CatBoostRegressor(**{k: v for k, v in cat_params.items() if k not in ['early_stopping_rounds', 'verbose']})
cat_final_model.set_params(iterations=cat_best_iter, verbose=False)
cat_final_model.fit(X_full_feat, y_full, sample_weight=full_weights, verbose=False)
cat_test_pred = np.clip(cat_final_model.predict(test_feat), 0, 1)

X_meta_test = make_meta_df(xgb_test_pred, cat_test_pred, test_proc)
final_test_preds = np.clip(meta_model.predict(X_meta_test), 0, 1)

# ============================================================
# 10. Save Final Submission
# ============================================================
print("\n[10] Saving Submission...")
submission = pd.DataFrame({
    'Index': test_orig['index'],
    'demand': final_test_preds
})

assert submission.shape == (41778, 2)
submission.to_csv(r'd:\gridathon\submission_weighted_stacked.csv', index=False)

# ============================================================
# 11. Final Report
# ============================================================
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Weighted XGBoost R2:  {xgb_r2:.6f}")
print(f"  Weighted CatBoost R2: {cat_r2:.6f}")
print(f"  Stacked R2:           {stacked_r2:.6f}")
print("  Ridge Coefficients:")
for feat, coef in zip(meta_features, meta_model.coef_):
    print(f"    {feat:20s}: {coef:.6f}")
print(f"  Sample Weights:       Mean={weights.mean():.4f}, Min={weights.min():.4f}, Max={weights.max():.4f}")
print(f"  Prediction Corr:      {corr:.4f}")
print(f"  Submission Shape:     {submission.shape}")
print("=" * 80)
