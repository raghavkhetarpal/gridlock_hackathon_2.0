import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.metrics import r2_score
from scipy.optimize import minimize
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("MULTI-SEED REGIME-SPECIALIZED PIPELINE")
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

def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

y_hw = hw_train_proc['demand']
z_hw = hw_target_transform(y_hw)

X_hw_tr = hw_train_proc[hw_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
z_hw_tr = z_hw[hw_train_proc['is_day_49'] == 0]
y_hw_tr = y_hw[hw_train_proc['is_day_49'] == 0]

X_hw_va = hw_train_proc[hw_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
z_hw_va = z_hw[hw_train_proc['is_day_49'] == 1]
y_hw_va = y_hw[hw_train_proc['is_day_49'] == 1]

# [2] & [3] Multi-Seed Highway Training
seeds = [42, 52, 62, 72, 82]
print(f"\n[2&3] Multi-Seed Highway Training (Seeds: {seeds})...")

cat_preds_va = []
xgb_preds_va = []

cat_test_preds = []
xgb_test_preds = []

# Final train data
X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49'])
z_hw_full = hw_target_transform(hw_train_proc['demand'])
X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

for seed in seeds:
    print(f"\n  --- SEED {seed} ---")
    
    # CatBoost
    cat_params = {
        'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
        'random_seed': seed, 'early_stopping_rounds': 100, 'verbose': False
    }
    cat_model = CatBoostRegressor(**cat_params)
    cat_model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
    best_iter_cat = cat_model.get_best_iteration()
    z_cat_va = cat_model.predict(X_hw_va)
    y_cat_va = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)
    cat_preds_va.append(y_cat_va)
    
    cat_r2 = r2_score(y_hw_va, y_cat_va)
    print(f"    CatBoost R2: {cat_r2:.6f} (Best Iter: {best_iter_cat})")
    
    # Final CatBoost
    cat_final_params = cat_params.copy()
    cat_final_params['iterations'] = best_iter_cat
    cat_final_params.pop('early_stopping_rounds', None)
    cat_final = CatBoostRegressor(**cat_final_params)
    cat_final.fit(X_hw_full, z_hw_full, verbose=False)
    cat_test_preds.append(cat_final.predict(X_hw_test))
    
    # XGBoost
    xgb_params = {
        'n_estimators': 3000, 'learning_rate': 0.03, 'max_depth': 8, 'subsample': 0.8,
        'colsample_bytree': 0.8, 'reg_alpha': 0.5, 'reg_lambda': 2.0,
        'random_state': seed, 'n_jobs': -1, 'tree_method': 'hist', 'early_stopping_rounds': 100
    }
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_hw_tr, z_hw_tr, eval_set=[(X_hw_va, z_hw_va)], verbose=False)
    best_iter_xgb = getattr(xgb_model, 'best_iteration', 3000)
    z_xgb_va = xgb_model.predict(X_hw_va)
    y_xgb_va = np.clip(hw_target_inv_transform(z_xgb_va), 0, 1)
    xgb_preds_va.append(y_xgb_va)
    
    xgb_r2 = r2_score(y_hw_va, y_xgb_va)
    print(f"    XGBoost R2:  {xgb_r2:.6f} (Best Iter: {best_iter_xgb})")
    
    # Final XGBoost
    xgb_final_params = xgb_params.copy()
    xgb_final_params['n_estimators'] = best_iter_xgb
    xgb_final_params.pop('early_stopping_rounds', None)
    xgb_final = xgb.XGBRegressor(**xgb_final_params)
    xgb_final.fit(X_hw_full, z_hw_full, verbose=False)
    xgb_test_preds.append(xgb_final.predict(X_hw_test))

# Average Validation Predictions
cat_avg_va = np.mean(cat_preds_va, axis=0)
xgb_avg_va = np.mean(xgb_preds_va, axis=0)

print(f"\n  Averaged CatBoost R2: {r2_score(y_hw_va, cat_avg_va):.6f}")
print(f"  Averaged XGBoost R2:  {r2_score(y_hw_va, xgb_avg_va):.6f}")

# [4] Optimize Highway Ensemble
print("\n[4] Optimizing Highway Ensemble...")
def optimize_weights(preds1, preds2, y_true):
    preds = np.column_stack([preds1, preds2])
    def obj(w): return -r2_score(y_true, np.dot(preds, w))
    res = minimize(obj, [0.5, 0.5], bounds=[(0, 1), (0, 1)], constraints={'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    w = res.x
    ens_pred = np.dot(preds, w)
    return w, r2_score(y_true, ens_pred), ens_pred

hw_w, hw_ens_r2, hw_ens_pred = optimize_weights(cat_avg_va, xgb_avg_va, y_hw_va)
print(f"  Optimized Highway Weights [CAT, XGB]: {hw_w.round(4)}")
print(f"  Final Highway Ensemble R2: {hw_ens_r2:.6f}")

# [5] Non-Highway Model
print("\n[5] Non-Highway Modeling...")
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
    pred_val_combined[pos] = hw_ens_pred[i]

for i, idx in enumerate(nh_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_nh_va.iloc[i]
    pred_val_combined[pos] = nh_pred_va[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")
print(f"  Comparison vs previous 0.848792 baseline: {combined_val_r2 - 0.848792:.6f}")

# [7] Variance Diagnostics
print("\n[7] Variance Diagnostics...")
cat_preds_va_arr = np.array(cat_preds_va)
xgb_preds_va_arr = np.array(xgb_preds_va)

all_preds_va_arr = np.concatenate([cat_preds_va_arr, xgb_preds_va_arr], axis=0)
corrs = np.corrcoef(all_preds_va_arr)
# exclude self-correlations
mask = ~np.eye(corrs.shape[0], dtype=bool)
avg_corr = corrs[mask].mean()

std_across_seeds = all_preds_va_arr.std(axis=0).mean()

best_single_hw_r2 = max([r2_score(y_hw_va, p) for p in cat_preds_va] + [r2_score(y_hw_va, p) for p in xgb_preds_va])

hw_res = y_hw_va - hw_ens_pred

print(f"  1. Variance across Highway seed predictions (mean std): {std_across_seeds:.4f}")
print(f"  2. Average pairwise prediction correlation: {avg_corr:.4f}")
print(f"  3. Standard deviation of averaged Highway predictions: {hw_ens_pred.std():.4f}")
print(f"  4. Seed averaging lift vs best single seed: {hw_ens_r2 - best_single_hw_r2:.6f}")
print(f"  5. Highway Residuals: Mean={hw_res.mean():.4f}, Std={hw_res.std():.4f}, MaxAbs={hw_res.abs().max():.4f}")

# [8] & [9] Final Training and Save Submission
print("\n[8] Final Processing & Save Submission...")

cat_test_avg_z = np.mean(cat_test_preds, axis=0)
xgb_test_avg_z = np.mean(xgb_test_preds, axis=0)

cat_test_avg_y = hw_target_inv_transform(cat_test_avg_z)
xgb_test_avg_y = hw_target_inv_transform(xgb_test_avg_z)

hw_test_ens = np.clip(hw_w[0] * cat_test_avg_y + hw_w[1] * xgb_test_avg_y, 0, 1)

# Non-Highway Retrain
X_nh_full = nh_train_proc.drop(columns=['demand', 'is_day_49'])
y_nh_full = nh_train_proc['demand']
X_nh_test = nh_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

nh_xgb_final_params = nh_xgb_params.copy()
nh_xgb_final_params['n_estimators'] = nh_xgb_best
nh_xgb_final_params.pop('early_stopping_rounds', None)
nh_xgb_final = xgb.XGBRegressor(**nh_xgb_final_params)
nh_xgb_final.fit(X_nh_full, y_nh_full, verbose=False)
nh_test_pred = np.clip(nh_xgb_final.predict(X_nh_test), 0, 1)

test_preds_combined = np.zeros(len(test_orig))
test_orig_idx = test_proc.index
hw_test_indices = hw_test_proc.index
nh_test_indices = nh_test_proc.index
idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}

for i, idx in enumerate(hw_test_indices):
    test_preds_combined[idx_map_te[idx]] = hw_test_ens[i]
for i, idx in enumerate(nh_test_indices):
    test_preds_combined[idx_map_te[idx]] = nh_test_pred[i]

submission = pd.DataFrame({
    'Index': test_orig['Index'],
    'demand': test_preds_combined
})

assert submission.shape == (41778, 2)
assert list(submission.columns) == ["Index", "demand"]
assert submission["Index"].equals(test_orig["Index"])

submission.to_csv(r'd:\gridathon\submission_multiseed_regime.csv', index=False)

# [10] Final Report
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print("  Individual Seed R2 (CatBoost):")
for i, s in enumerate(seeds): print(f"    Seed {s}: {r2_score(y_hw_va, cat_preds_va[i]):.6f}")
print("  Individual Seed R2 (XGBoost):")
for i, s in enumerate(seeds): print(f"    Seed {s}: {r2_score(y_hw_va, xgb_preds_va[i]):.6f}")
print("-" * 40)
print(f"  Averaged Highway CatBoost R2: {r2_score(y_hw_va, cat_avg_va):.6f}")
print(f"  Averaged Highway XGBoost R2:  {r2_score(y_hw_va, xgb_avg_va):.6f}")
print(f"  Highway Blended R2:           {hw_ens_r2:.6f}")
print(f"  Optimized Highway Weights:    [CAT: {hw_w[0]:.4f}, XGB: {hw_w[1]:.4f}]")
print(f"  Non-Highway R2:               {nh_r2:.6f}")
print("-" * 40)
print(f"  Combined Final R2:            {combined_val_r2:.6f}")
print(f"  Submission Shape:             {submission.shape}")
print("=" * 80)
