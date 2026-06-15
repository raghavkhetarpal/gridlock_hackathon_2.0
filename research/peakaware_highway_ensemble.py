import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.metrics import r2_score, roc_auc_score, precision_score, recall_score
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("TWO-STAGE HIGHWAY PEAK-AWARE PIPELINE")
print("=" * 80)

# [1] Load Data
print("\n[1] Loading stable processed data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

bad_feats = [
    'demand_lag_day48', 'geohash_time_mean_demand', 'geohash_hour_mean', 
    'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean',
    'geo_timestamp_mean', 'geo_timestamp_std', 'roadtype_timestamp_mean', 'timestamp_mean',
    'geo_l5_hour_mean', 'hour_mean', 'geo_hour_count', 'geo_l5_hour_count'
]
train_proc = train_proc.drop(columns=[c for c in bad_feats if c in train_proc.columns])
test_proc = test_proc.drop(columns=[c for c in bad_feats if c in test_proc.columns])

is_day_49_tr = train_proc['is_day_49'] == 1
is_day_48_tr = train_proc['is_day_49'] == 0

is_hw_tr = train_proc['roadtype_Highway'] == 1
is_hw_te = test_proc['roadtype_Highway'] == 1

hw_train_proc = train_proc[is_hw_tr].copy()
nh_train_proc = train_proc[~is_hw_tr].copy()

hw_test_proc = test_proc[is_hw_te].copy()
nh_test_proc = test_proc[~is_hw_te].copy()

# Secondary features for highway
for df in [hw_train_proc, hw_test_proc]:
    df['lanes_x_large'] = df['numberoflanes'] * df['largevehicles_allowed']
    df['lat_x_lon'] = df['latitude'] * df['longitude']
    df['highway_x_max'] = df['roadtype_Highway'] * df['is_max_demand']

# [2] Highway Peak Classifier
print("\n[2] Highway Peak Classifier...")
y_hw = hw_train_proc['demand']
y_peak_hw = (y_hw >= 0.80).astype(int)

print(f"  Class Balance (demand >= 0.80):")
print(y_peak_hw.value_counts(normalize=True))
print(f"  Peak row count: {y_peak_hw.sum()}")

X_hw_tr = hw_train_proc[hw_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_peak_tr = y_peak_hw[hw_train_proc['is_day_49'] == 0]

X_hw_va = hw_train_proc[hw_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_peak_va = y_peak_hw[hw_train_proc['is_day_49'] == 1]
y_hw_va = y_hw[hw_train_proc['is_day_49'] == 1]

clf_params = {
    'iterations': 2000, 'depth': 6, 'learning_rate': 0.03,
    'loss_function': 'Logloss', 'eval_metric': 'AUC',
    'early_stopping_rounds': 100, 'random_seed': 42, 'verbose': False
}
hw_clf = CatBoostClassifier(**clf_params)
print("  >> Training...")
hw_clf.fit(X_hw_tr, y_peak_tr, eval_set=(X_hw_va, y_peak_va))

p_peak_va = hw_clf.predict_proba(X_hw_va)[:, 1]
p_class_va = (p_peak_va >= 0.5).astype(int)

auc_val = roc_auc_score(y_peak_va, p_peak_va)
prec_val = precision_score(y_peak_va, p_class_va, zero_division=0)
rec_val = recall_score(y_peak_va, p_class_va, zero_division=0)

print(f"  AUC: {auc_val:.4f}")
print(f"  Precision: {prec_val:.4f}")
print(f"  Recall: {rec_val:.4f}")
print(f"  Pred Prob Dist: Mean={p_peak_va.mean():.4f}, Min={p_peak_va.min():.4f}, Max={p_peak_va.max():.4f}")

# [3] Split Highway Regression
print("\n[3] Highway Peak/Low Regression Models...")
def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

y_hw_tr_raw = y_hw[hw_train_proc['is_day_49'] == 0]
z_hw_tr_raw = hw_target_transform(y_hw_tr_raw)

is_peak_tr = y_peak_tr == 1

X_hw_low_tr = X_hw_tr[~is_peak_tr]
z_hw_low_tr = z_hw_tr_raw[~is_peak_tr]

X_hw_peak_tr = X_hw_tr[is_peak_tr]
z_hw_peak_tr = z_hw_tr_raw[is_peak_tr]

z_hw_va = hw_target_transform(y_hw_va)

# Model H_LOW
print("  >> Training H_LOW (demand < 0.80)...")
h_low_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'random_seed': 42, 'early_stopping_rounds': 100, 'verbose': False
}
hw_low = CatBoostRegressor(**h_low_params)
hw_low.fit(X_hw_low_tr, z_hw_low_tr, eval_set=(X_hw_va, z_hw_va)) 

# Model H_PEAK
print("  >> Training H_PEAK (demand >= 0.80)...")
h_peak_params = {
    'iterations': 4000, 'learning_rate': 0.02, 'depth': 10, 'l2_leaf_reg': 7,
    'loss_function': 'Huber:delta=0.1', 'random_seed': 42, 'early_stopping_rounds': 100, 'verbose': False
}
hw_peak = CatBoostRegressor(**h_peak_params)
hw_peak.fit(X_hw_peak_tr, z_hw_peak_tr, eval_set=(X_hw_va, z_hw_va))

# [4] Peak-Aware Blending
print("\n[4] Peak-Aware Blending for Highway...")
z_low_pred = hw_low.predict(X_hw_va)
z_peak_pred = hw_peak.predict(X_hw_va)

pred_low_va = hw_target_inv_transform(z_low_pred)
pred_peak_va = hw_target_inv_transform(z_peak_pred)

hw_blend_pred = p_peak_va * pred_peak_va + (1 - p_peak_va) * pred_low_va
hw_blend_pred = np.clip(hw_blend_pred, 0, 1)

hw_blend_r2 = r2_score(y_hw_va, hw_blend_pred)
print(f"  Highway Blended R2: {hw_blend_r2:.6f}")
print(f"  Comparison vs previous 0.3514 Highway R2: {hw_blend_r2 - 0.3514:.6f}")

# [5] Non-Highway Model
print("\n[5] Non-Highway Model...")
y_nh = nh_train_proc['demand']
X_nh_tr = nh_train_proc[nh_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_nh_tr = y_nh[nh_train_proc['is_day_49'] == 0]

X_nh_va = nh_train_proc[nh_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_nh_va = y_nh[nh_train_proc['is_day_49'] == 1]

nh_xgb_params = {
    'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6, 'subsample': 0.8,
    'colsample_bytree': 0.8, 'min_child_weight': 5, 'gamma': 0.1, 'reg_alpha': 0.1,
    'reg_lambda': 1.0, 'random_state': 42, 'n_jobs': -1, 'tree_method': 'hist',
    'early_stopping_rounds': 50
}
print("  >> Training Non-Highway XGBoost...")
nh_xgb = xgb.XGBRegressor(**nh_xgb_params)
nh_xgb.fit(X_nh_tr, y_nh_tr, eval_set=[(X_nh_va, y_nh_va)], verbose=False)
nh_xgb_best = getattr(nh_xgb, 'best_iteration', 1000)
nh_pred_va = np.clip(nh_xgb.predict(X_nh_va), 0, 1)
nh_r2 = r2_score(y_nh_va, nh_pred_va)
print(f"  Non-Highway XGBoost R2: {nh_r2:.6f}")

# [6] Final Validation Reconstruction
print("\n[6] Final Validation Reconstruction...")
y_val_combined = np.zeros(is_day_49_tr.sum())
pred_val_combined = np.zeros(is_day_49_tr.sum())

val_orig_idx = train_proc[is_day_49_tr].index
idx_map = {idx: i for i, idx in enumerate(val_orig_idx)}

hw_val_indices = hw_train_proc[hw_train_proc['is_day_49'] == 1].index
nh_val_indices = nh_train_proc[nh_train_proc['is_day_49'] == 1].index

for i, idx in enumerate(hw_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_hw_va.iloc[i]
    pred_val_combined[pos] = hw_blend_pred[i]

for i, idx in enumerate(nh_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_nh_va.iloc[i]
    pred_val_combined[pos] = nh_pred_va[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")
print(f"  Comparison vs previous 0.848792 baseline: {combined_val_r2 - 0.848792:.6f}")

# [7] Extreme Value Analysis
print("\n[7] Extreme Value Analysis...")
demand_80_mask = y_val_combined >= 0.80
demand_100_mask = y_val_combined == 1.0

if demand_80_mask.sum() > 0:
    preds_80 = pred_val_combined[demand_80_mask]
    y_80 = y_val_combined[demand_80_mask]
    r2_80 = r2_score(y_80, preds_80)
    print(f"  Performance on demand >= 0.80:")
    print(f"    Count: {demand_80_mask.sum()}")
    print(f"    R2: {r2_80:.4f}")
    print(f"    Mean Prediction: {preds_80.mean():.4f}")
    print(f"    Residuals: Mean={(y_80 - preds_80).mean():.4f}, MaxAbs={np.abs(y_80 - preds_80).max():.4f}")

if demand_100_mask.sum() > 0:
    preds_100 = pred_val_combined[demand_100_mask]
    y_100 = y_val_combined[demand_100_mask]
    r2_100 = r2_score(y_100, preds_100)
    print(f"\n  Performance on demand == 1.0:")
    print(f"    Count: {demand_100_mask.sum()}")
    print(f"    R2: {r2_100:.4f}")
    print(f"    Mean Prediction: {preds_100.mean():.4f}")
    print(f"    Residuals: Mean={(y_100 - preds_100).mean():.4f}, MaxAbs={np.abs(y_100 - preds_100).max():.4f}")

# [8] Feature Importance
print("\n[8] Highway Feature Importance (Top 5)...")
def print_top(model, name):
    imp = pd.Series(model.get_feature_importance(), index=X_hw_tr.columns).sort_values(ascending=False)
    print(f"  {name}:")
    for feat, v in imp.head(5).items():
        print(f"    {feat:25s} {v:.4f}")

print_top(hw_clf, "Highway Classifier")
print_top(hw_peak, "Highway H_PEAK Regressor")
print_top(hw_low, "Highway H_LOW Regressor")

# [9] Final Training
print("\n[9] Final Training on FULL Data...")

X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49'])
y_hw_full = hw_train_proc['demand']
y_peak_hw_full = (y_hw_full >= 0.80).astype(int)

z_hw_full = hw_target_transform(y_hw_full)
is_peak_full = y_peak_hw_full == 1

X_hw_low_full = X_hw_full[~is_peak_full]
z_hw_low_full = z_hw_full[~is_peak_full]

X_hw_peak_full = X_hw_full[is_peak_full]
z_hw_peak_full = z_hw_full[is_peak_full]

X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

# Highway Classifier Retrain
hw_clf_final_params = clf_params.copy()
hw_clf_final_params['iterations'] = hw_clf.get_best_iteration()
hw_clf_final_params.pop('early_stopping_rounds', None)
hw_clf_final = CatBoostClassifier(**hw_clf_final_params)
hw_clf_final.fit(X_hw_full, y_peak_hw_full, verbose=False)

p_peak_te = hw_clf_final.predict_proba(X_hw_test)[:, 1]

# Highway LOW Retrain
hw_low_final_params = h_low_params.copy()
hw_low_final_params['iterations'] = hw_low.get_best_iteration()
hw_low_final_params.pop('early_stopping_rounds', None)
hw_low_final = CatBoostRegressor(**hw_low_final_params)
hw_low_final.fit(X_hw_low_full, z_hw_low_full, verbose=False)

z_low_te = hw_low_final.predict(X_hw_test)
pred_low_te = hw_target_inv_transform(z_low_te)

# Highway PEAK Retrain
hw_peak_final_params = h_peak_params.copy()
hw_peak_final_params['iterations'] = hw_peak.get_best_iteration()
hw_peak_final_params.pop('early_stopping_rounds', None)
hw_peak_final = CatBoostRegressor(**hw_peak_final_params)
hw_peak_final.fit(X_hw_peak_full, z_hw_peak_full, verbose=False)

z_peak_te = hw_peak_final.predict(X_hw_test)
pred_peak_te = hw_target_inv_transform(z_peak_te)

# Blending test
hw_blend_te = p_peak_te * pred_peak_te + (1 - p_peak_te) * pred_low_te
hw_blend_te = np.clip(hw_blend_te, 0, 1)

# Non-Highway Retrain
X_nh_full = nh_train_proc.drop(columns=['demand', 'is_day_49'])
y_nh_full = nh_train_proc['demand']
X_nh_test = nh_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

nh_xgb_final_params = nh_xgb_params.copy()
nh_xgb_final_params['n_estimators'] = nh_xgb_best
nh_xgb_final_params.pop('early_stopping_rounds', None)
nh_xgb_final = xgb.XGBRegressor(**nh_xgb_final_params)
nh_xgb_final.fit(X_nh_full, y_nh_full, verbose=False)

nh_pred_te = np.clip(nh_xgb_final.predict(X_nh_test), 0, 1)

# [10] Save Final Submission
print("\n[10] Saving Submission...")

test_preds_combined = np.zeros(len(test_orig))
test_orig_idx = test_proc.index
hw_test_indices = hw_test_proc.index
nh_test_indices = nh_test_proc.index
idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}

for i, idx in enumerate(hw_test_indices):
    test_preds_combined[idx_map_te[idx]] = hw_blend_te[i]
for i, idx in enumerate(nh_test_indices):
    test_preds_combined[idx_map_te[idx]] = nh_pred_te[i]

submission = pd.DataFrame({
    'Index': test_orig['Index'],
    'demand': test_preds_combined
})

assert submission.shape == (41778, 2)
assert list(submission.columns) == ["Index", "demand"]
assert submission["Index"].equals(test_orig["Index"])

submission.to_csv(r'd:\gridathon\submission_peakaware_highway.csv', index=False)

# [11] Final Report
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Highway Classifier AUC:   {auc_val:.4f}")
print(f"  Highway Blended R2:       {hw_blend_r2:.6f}")
print(f"  Non-Highway R2:           {nh_r2:.6f}")
print("-" * 40)
print(f"  Combined Final R2:        {combined_val_r2:.6f}")
print("-" * 40)
print("  demand==1.0 Performance:")
if demand_100_mask.sum() > 0:
    print(f"    R2: {r2_100:.4f}, Mean Pred: {preds_100.mean():.4f}")
else:
    print("    No demand==1.0 rows in val.")
print(f"  Submission Shape:         {submission.shape}")
print("=" * 80)
