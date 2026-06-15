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
print("REGIME-SPECIALIZED MODELING PIPELINE")
print("=" * 80)

# ============================================================
# 1. Restore Best Stable Pipeline
# ============================================================
print("\n[1] Loading stable processed data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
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

# We need is_day_49 for splitting
is_day_49_tr = train_proc['is_day_49'] == 1
is_day_48_tr = train_proc['is_day_49'] == 0

# ============================================================
# 2. Split Data Into Regimes
# ============================================================
print("\n[2] Splitting Data into Regimes...")
is_highway_tr = train_proc['roadtype_Highway'] == 1
is_highway_te = test_proc['roadtype_Highway'] == 1

hw_train_mask = is_highway_tr & is_day_48_tr
hw_val_mask = is_highway_tr & is_day_49_tr

nh_train_mask = (~is_highway_tr) & is_day_48_tr
nh_val_mask = (~is_highway_tr) & is_day_49_tr

print(f"  Highway rows:")
print(f"    Train (Day 48): {hw_train_mask.sum()}")
print(f"    Val (Day 49):   {hw_val_mask.sum()}")
print(f"    Target Mean:    {train_proc.loc[is_highway_tr, 'demand'].mean():.4f}")
print(f"    Target Std:     {train_proc.loc[is_highway_tr, 'demand'].std():.4f}")

print(f"\n  Non-Highway rows:")
print(f"    Train (Day 48): {nh_train_mask.sum()}")
print(f"    Val (Day 49):   {nh_val_mask.sum()}")
print(f"    Target Mean:    {train_proc.loc[~is_highway_tr, 'demand'].mean():.4f}")
print(f"    Target Std:     {train_proc.loc[~is_highway_tr, 'demand'].std():.4f}")

# Highway Secondary Features
hw_train_proc = train_proc[is_highway_tr].copy()
hw_test_proc = test_proc[is_highway_te].copy()

hw_train_proc['lanes_x_large'] = hw_train_proc['numberoflanes'] * hw_train_proc['largevehicles_allowed']
hw_train_proc['lat_x_lon'] = hw_train_proc['latitude'] * hw_train_proc['longitude']
hw_train_proc['highway_x_max'] = hw_train_proc['roadtype_Highway'] * hw_train_proc['is_max_demand']

hw_test_proc['lanes_x_large'] = hw_test_proc['numberoflanes'] * hw_test_proc['largevehicles_allowed']
hw_test_proc['lat_x_lon'] = hw_test_proc['latitude'] * hw_test_proc['longitude']
hw_test_proc['highway_x_max'] = hw_test_proc['roadtype_Highway'] * hw_test_proc['is_max_demand']

nh_train_proc = train_proc[~is_highway_tr].copy()
nh_test_proc = test_proc[~is_highway_te].copy()

# ============================================================
# 3. Highway Modeling
# ============================================================
print("\n[3] Highway Modeling...")

def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

y_hw = hw_train_proc['demand']
z_hw = hw_target_transform(y_hw)

print(f"  Highway Target Transform stats:")
print(f"    Original skewness:    {stats.skew(y_hw):.4f}")
print(f"    Transformed skewness: {stats.skew(z_hw):.4f}")

X_hw_tr = hw_train_proc[hw_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
z_hw_tr = z_hw[hw_train_proc['is_day_49'] == 0]
y_hw_tr = y_hw[hw_train_proc['is_day_49'] == 0]

X_hw_va = hw_train_proc[hw_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
z_hw_va = z_hw[hw_train_proc['is_day_49'] == 1]
y_hw_va = y_hw[hw_train_proc['is_day_49'] == 1]

# Highway CatBoost
print("\n  >> Training Highway CatBoost...")
hw_cat_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'random_seed': 42, 'early_stopping_rounds': 100, 'verbose': 500
}
hw_cat = CatBoostRegressor(**hw_cat_params)
hw_cat.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
hw_cat_best = hw_cat.get_best_iteration()
z_hw_cat_pred = hw_cat.predict(X_hw_va)
y_hw_cat_pred = np.clip(hw_target_inv_transform(z_hw_cat_pred), 0, 1)
hw_cat_r2 = r2_score(y_hw_va, y_hw_cat_pred)

# Highway XGBoost
print("\n  >> Training Highway XGBoost...")
hw_xgb_params = {
    'n_estimators': 3000, 'learning_rate': 0.03, 'max_depth': 8, 'subsample': 0.8,
    'colsample_bytree': 0.8, 'reg_alpha': 0.5, 'reg_lambda': 2.0,
    'random_state': 42, 'n_jobs': -1, 'tree_method': 'hist', 'early_stopping_rounds': 100
}
hw_xgb = xgb.XGBRegressor(**hw_xgb_params)
hw_xgb.fit(X_hw_tr, z_hw_tr, eval_set=[(X_hw_va, z_hw_va)], verbose=500)
hw_xgb_best = getattr(hw_xgb, 'best_iteration', 3000)
z_hw_xgb_pred = hw_xgb.predict(X_hw_va)
y_hw_xgb_pred = np.clip(hw_target_inv_transform(z_hw_xgb_pred), 0, 1)
hw_xgb_r2 = r2_score(y_hw_va, y_hw_xgb_pred)

print(f"\n  Highway CatBoost R2: {hw_cat_r2:.6f}")
print(f"  Highway XGBoost R2:  {hw_xgb_r2:.6f}")

# ============================================================
# 4. Non-Highway Modeling
# ============================================================
print("\n[4] Non-Highway Modeling...")

y_nh = nh_train_proc['demand']
X_nh_tr = nh_train_proc[nh_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_nh_tr = y_nh[nh_train_proc['is_day_49'] == 0]

X_nh_va = nh_train_proc[nh_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_nh_va = y_nh[nh_train_proc['is_day_49'] == 1]

nh_cat_params = {
    'iterations': 1000, 'learning_rate': 0.05, 'depth': 6, 'l2_leaf_reg': 3,
    'random_seed': 42, 'early_stopping_rounds': 50, 'verbose': 200
}
nh_cat = CatBoostRegressor(**nh_cat_params)
print("  >> Training Non-Highway CatBoost...")
nh_cat.fit(X_nh_tr, y_nh_tr, eval_set=(X_nh_va, y_nh_va))
nh_cat_best = nh_cat.get_best_iteration()
y_nh_cat_pred = np.clip(nh_cat.predict(X_nh_va), 0, 1)
nh_cat_r2 = r2_score(y_nh_va, y_nh_cat_pred)

nh_xgb_params = {
    'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6, 'subsample': 0.8,
    'colsample_bytree': 0.8, 'min_child_weight': 5, 'gamma': 0.1, 'reg_alpha': 0.1,
    'reg_lambda': 1.0, 'random_state': 42, 'n_jobs': -1, 'tree_method': 'hist',
    'early_stopping_rounds': 50
}
nh_xgb = xgb.XGBRegressor(**nh_xgb_params)
print("  >> Training Non-Highway XGBoost...")
nh_xgb.fit(X_nh_tr, y_nh_tr, eval_set=[(X_nh_va, y_nh_va)], verbose=200)
nh_xgb_best = getattr(nh_xgb, 'best_iteration', 1000)
y_nh_xgb_pred = np.clip(nh_xgb.predict(X_nh_va), 0, 1)
nh_xgb_r2 = r2_score(y_nh_va, y_nh_xgb_pred)

print(f"\n  Non-Highway CatBoost R2: {nh_cat_r2:.6f}")
print(f"  Non-Highway XGBoost R2:  {nh_xgb_r2:.6f}")

# ============================================================
# 5. Regime-Specific Ensembles
# ============================================================
print("\n[5] Optimizing Regime Ensembles...")

def optimize_weights(preds1, preds2, y_true):
    preds = np.column_stack([preds1, preds2])
    def obj(w): return -r2_score(y_true, np.dot(preds, w))
    res = minimize(obj, [0.5, 0.5], bounds=[(0, 1), (0, 1)], constraints={'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    w = res.x
    ens_pred = np.dot(preds, w)
    return w, r2_score(y_true, ens_pred), ens_pred

hw_w, hw_ens_r2, y_hw_ens_pred = optimize_weights(y_hw_cat_pred, y_hw_xgb_pred, y_hw_va)
nh_w, nh_ens_r2, y_nh_ens_pred = optimize_weights(y_nh_cat_pred, y_nh_xgb_pred, y_nh_va)

print(f"  Highway Optimal Weights [CAT, XGB]: {hw_w.round(4)}")
print(f"  Highway Ensemble R2: {hw_ens_r2:.6f}")
print(f"  Non-Highway Optimal Weights [CAT, XGB]: {nh_w.round(4)}")
print(f"  Non-Highway Ensemble R2: {nh_ens_r2:.6f}")

# ============================================================
# 6. Full Validation Reconstruction
# ============================================================
print("\n[6] Reconstructing Full Validation...")

y_val_combined = np.zeros(is_day_49_tr.sum())
pred_val_combined = np.zeros(is_day_49_tr.sum())

# We need to map back to original Day 49 index
val_orig_idx = train_proc[is_day_49_tr].index

hw_val_indices = hw_train_proc[hw_train_proc['is_day_49'] == 1].index
nh_val_indices = nh_train_proc[nh_train_proc['is_day_49'] == 1].index

# Create a mapping from original index to positional index in val array
idx_map = {idx: i for i, idx in enumerate(val_orig_idx)}

for i, idx in enumerate(hw_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_hw_va.iloc[i]
    pred_val_combined[pos] = y_hw_ens_pred[i]

for i, idx in enumerate(nh_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_nh_va.iloc[i]
    pred_val_combined[pos] = y_nh_ens_pred[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")
print(f"  Comparison vs previous 0.8475 baseline: {combined_val_r2 - 0.8475:.6f}")

# ============================================================
# 7. Diagnostic Analysis
# ============================================================
print("\n[7] Diagnostic Analysis...")

hw_res = y_hw_va - y_hw_ens_pred
nh_res = y_nh_va - y_nh_ens_pred

print(f"  1. Highway Residuals: Mean={hw_res.mean():.4f}, Std={hw_res.std():.4f}, MaxAbs={hw_res.abs().max():.4f}")
print(f"  2. Non-Highway Residuals: Mean={nh_res.mean():.4f}, Std={nh_res.std():.4f}, MaxAbs={nh_res.abs().max():.4f}")

rt_types = ['Highway', 'Street', 'Residential']
print("  3. R2 by RoadType:")
for rt in rt_types:
    if rt == 'Highway':
        print(f"     Highway: {hw_ens_r2:.4f}")
    else:
        rt_mask = nh_train_proc.loc[nh_val_indices, f'roadtype_{rt}'] == 1
        # Extract subset of nh_ens_pred
        mask_arr = rt_mask.values
        if mask_arr.sum() > 0:
            sub_y = y_nh_va[mask_arr]
            sub_p = y_nh_ens_pred[mask_arr]
            print(f"     {rt:10s}: {r2_score(sub_y, sub_p):.4f}")

demand1_mask = y_val_combined == 1.0
if demand1_mask.sum() > 0:
    demand1_preds = pred_val_combined[demand1_mask]
    print(f"  4. demand==1.0 Predictions: Mean={demand1_preds.mean():.4f}, Min={demand1_preds.min():.4f}, Max={demand1_preds.max():.4f} (Count: {demand1_mask.sum()})")
else:
    print("  4. No demand==1.0 rows in Day 49.")

# ============================================================
# 9. Final Training
# ============================================================
print("\n[9] Final Training on FULL Data...")

X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49'])
z_hw_full = hw_target_transform(hw_train_proc['demand'])

X_nh_full = nh_train_proc.drop(columns=['demand', 'is_day_49'])
y_nh_full = nh_train_proc['demand']

X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')
X_nh_test = nh_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

# Highway Retrain
print("  >> Highway...")
hw_cat_final_params = hw_cat_params.copy()
hw_cat_final_params['iterations'] = hw_cat_best
hw_cat_final_params.pop('early_stopping_rounds', None)
hw_cat_final = CatBoostRegressor(**hw_cat_final_params)
hw_cat_final.fit(X_hw_full, z_hw_full, verbose=False)
z_hw_cat_test = hw_cat_final.predict(X_hw_test)

hw_xgb_final_params = hw_xgb_params.copy()
hw_xgb_final_params['n_estimators'] = hw_xgb_best
hw_xgb_final_params.pop('early_stopping_rounds', None)
hw_xgb_final = xgb.XGBRegressor(**hw_xgb_final_params)
hw_xgb_final.fit(X_hw_full, z_hw_full, verbose=0)
z_hw_xgb_test = hw_xgb_final.predict(X_hw_test)

y_hw_test_ens = np.clip(hw_target_inv_transform(hw_w[0] * z_hw_cat_test + hw_w[1] * z_hw_xgb_test), 0, 1)

# Non-Highway Retrain
print("  >> Non-Highway...")
nh_cat_final_params = nh_cat_params.copy()
nh_cat_final_params['iterations'] = nh_cat_best
nh_cat_final_params.pop('early_stopping_rounds', None)
nh_cat_final = CatBoostRegressor(**nh_cat_final_params)
nh_cat_final.fit(X_nh_full, y_nh_full, verbose=False)
y_nh_cat_test = np.clip(nh_cat_final.predict(X_nh_test), 0, 1)

nh_xgb_final_params = nh_xgb_params.copy()
nh_xgb_final_params['n_estimators'] = nh_xgb_best
nh_xgb_final_params.pop('early_stopping_rounds', None)
nh_xgb_final = xgb.XGBRegressor(**nh_xgb_final_params)
nh_xgb_final.fit(X_nh_full, y_nh_full, verbose=0)
y_nh_xgb_test = np.clip(nh_xgb_final.predict(X_nh_test), 0, 1)

y_nh_test_ens = np.clip(nh_w[0] * y_nh_cat_test + nh_w[1] * y_nh_xgb_test, 0, 1)

# ============================================================
# 10. Save Submission
# ============================================================
print("\n[10] Saving Submission...")

# Map test predictions back to full array
test_preds_combined = np.zeros(len(test_orig))

test_orig_idx = test_proc.index
hw_test_indices = hw_test_proc.index
nh_test_indices = nh_test_proc.index

idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}

for i, idx in enumerate(hw_test_indices):
    pos = idx_map_te[idx]
    test_preds_combined[pos] = y_hw_test_ens[i]

for i, idx in enumerate(nh_test_indices):
    pos = idx_map_te[idx]
    test_preds_combined[pos] = y_nh_test_ens[i]

submission = pd.DataFrame({
    'Index': test_orig['Index'],
    'demand': test_preds_combined
})

assert submission.shape == (41778, 2)
submission.to_csv(r'd:\gridathon\submission_regime_specialized.csv', index=False)

# ============================================================
# 11. Final Report
# ============================================================
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Highway CatBoost R2:     {hw_cat_r2:.6f}")
print(f"  Highway XGBoost R2:      {hw_xgb_r2:.6f}")
print(f"  Highway Ensemble R2:     {hw_ens_r2:.6f}  (Weights CAT: {hw_w[0]:.4f}, XGB: {hw_w[1]:.4f})")
print("-" * 40)
print(f"  Non-Highway CatBoost R2: {nh_cat_r2:.6f}")
print(f"  Non-Highway XGBoost R2:  {nh_xgb_r2:.6f}")
print(f"  Non-Highway Ensemble R2: {nh_ens_r2:.6f}  (Weights CAT: {nh_w[0]:.4f}, XGB: {nh_w[1]:.4f})")
print("-" * 40)
print(f"  Combined Final R2:       {combined_val_r2:.6f}")
print("=" * 80)
