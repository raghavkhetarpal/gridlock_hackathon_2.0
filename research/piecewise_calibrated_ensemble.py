import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.metrics import r2_score
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PIECEWISE CALIBRATED ENSEMBLE PIPELINE")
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

# [2] Highway CatBoost Seed 52
print("\n[2] Highway CatBoost Training (Seed 52)...")

cat_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'random_seed': 52, 'early_stopping_rounds': 100, 'verbose': False
}
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_cat = cat_model.get_best_iteration()
z_cat_va = cat_model.predict(X_hw_va)
hw_pred_va = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)

print(f"  Highway R2 (Uncalibrated): {r2_score(y_hw_va, hw_pred_va):.6f}")

print("\n[2] Highway Prediction Distribution Analysis...")
print("  Prediction Percentiles:")
pcts = [0, 25, 50, 75, 90, 95, 99, 100]
pct_vals = np.percentile(hw_pred_va, pcts)
for p, v in zip(pcts, pct_vals):
    print(f"    {p}th: {v:.4f}")

hw_res = y_hw_va - hw_pred_va
def get_mean_res(mask): return hw_res[mask].mean() if mask.sum() > 0 else 0.0

print("\n  Residuals by Prediction Bucket:")
print(f"    0.0 - 0.2: {get_mean_res((hw_pred_va >= 0.0) & (hw_pred_va < 0.2)):.4f}")
print(f"    0.2 - 0.4: {get_mean_res((hw_pred_va >= 0.2) & (hw_pred_va < 0.4)):.4f}")
print(f"    0.4 - 0.6: {get_mean_res((hw_pred_va >= 0.4) & (hw_pred_va < 0.6)):.4f}")
print(f"    0.6 - 0.8: {get_mean_res((hw_pred_va >= 0.6) & (hw_pred_va < 0.8)):.4f}")
print(f"    0.8 - 1.0: {get_mean_res(hw_pred_va >= 0.8):.4f}")

print("\n  Residuals by Target Bucket:")
print(f"    0.0 - 0.2: {get_mean_res((y_hw_va >= 0.0) & (y_hw_va < 0.2)):.4f}")
print(f"    0.2 - 0.4: {get_mean_res((y_hw_va >= 0.2) & (y_hw_va < 0.4)):.4f}")
print(f"    0.4 - 0.6: {get_mean_res((y_hw_va >= 0.4) & (y_hw_va < 0.6)):.4f}")
print(f"    0.6 - 0.8: {get_mean_res((y_hw_va >= 0.6) & (y_hw_va < 0.8)):.4f}")
print(f"    0.8 - 1.0: {get_mean_res(y_hw_va >= 0.8):.4f}")

print("\n  Mean underprediction (y - pred) at extremes:")
print(f"    pred > 0.6: {get_mean_res(hw_pred_va > 0.6):.4f}")
print(f"    pred > 0.7: {get_mean_res(hw_pred_va > 0.7):.4f}")
print(f"    pred > 0.8: {get_mean_res(hw_pred_va > 0.8):.4f}")

# [3] & [4] Piecewise Calibration Search
print("\n[3&4] Piecewise Calibration Search...")
best_r2 = -1
best_params = {}
best_cal_pred = None

t1_list = [0.4, 0.5, 0.6]
t2_list = [0.6, 0.7, 0.8]
gamma_list = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05]

for t1 in t1_list:
    for t2 in t2_list:
        if t1 >= t2: continue
        for g1 in gamma_list:
            for g2 in gamma_list:
                for g3 in gamma_list:
                    # Enforce continuity/monotonicity at boundaries:
                    # T1**g1 <= T1**g2 => g1 >= g2 (since T1 < 1)
                    # T2**g2 <= T2**g3 => g2 >= g3
                    if not (g1 >= g2 >= g3): continue
                    
                    cal = np.zeros_like(hw_pred_va)
                    m1 = hw_pred_va < t1
                    m2 = (hw_pred_va >= t1) & (hw_pred_va < t2)
                    m3 = hw_pred_va >= t2
                    
                    cal[m1] = hw_pred_va[m1] ** g1
                    cal[m2] = hw_pred_va[m2] ** g2
                    cal[m3] = hw_pred_va[m3] ** g3
                    
                    # Double check monotonicity
                    sort_idx = np.argsort(hw_pred_va)
                    if not np.all(np.diff(cal[sort_idx]) >= -1e-5):
                        continue
                        
                    cal = np.clip(cal, 0, 1)
                    r2 = r2_score(y_hw_va, cal)
                    if r2 > best_r2:
                        best_r2 = r2
                        best_params = {'t1': t1, 't2': t2, 'g1': g1, 'g2': g2, 'g3': g3}
                        best_cal_pred = cal

print(f"  Best Piecewise Params: {best_params}")
print(f"  Calibrated Highway R2: {best_r2:.6f}")
print(f"  Comparison vs previous 0.430203: {best_r2 - 0.430203:.6f}")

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
    pred_val_combined[pos] = best_cal_pred[i]

for i, idx in enumerate(nh_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_nh_va.iloc[i]
    pred_val_combined[pos] = nh_pred_va[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")
print(f"  Comparison vs previous 0.857377 baseline: {combined_val_r2 - 0.857377:.6f}")

# [7] Residual Diagnostics
print("\n[7] Residual Diagnostics (Post-Calibration)...")
hw_res_cal = y_hw_va - best_cal_pred
def get_mean_res_cal(mask): return hw_res_cal[mask].mean() if mask.sum() > 0 else 0.0

print(f"  1. Highway Residuals: Mean={hw_res_cal.mean():.4f}, Std={hw_res_cal.std():.4f}")
print("  2. Residuals by Prediction Bucket:")
print(f"       0.0 - 0.2: {get_mean_res_cal((best_cal_pred >= 0.0) & (best_cal_pred < 0.2)):.4f}")
print(f"       0.2 - 0.4: {get_mean_res_cal((best_cal_pred >= 0.2) & (best_cal_pred < 0.4)):.4f}")
print(f"       0.4 - 0.6: {get_mean_res_cal((best_cal_pred >= 0.4) & (best_cal_pred < 0.6)):.4f}")
print(f"       0.6 - 0.8: {get_mean_res_cal((best_cal_pred >= 0.6) & (best_cal_pred < 0.8)):.4f}")
print(f"       0.8 - 1.0: {get_mean_res_cal(best_cal_pred >= 0.8):.4f}")

demand_100_mask = y_val_combined == 1.0
if demand_100_mask.sum() > 0:
    preds_100 = pred_val_combined[demand_100_mask]
    y_100 = y_val_combined[demand_100_mask]
    print(f"  3. demand==1.0 Performance:")
    print(f"       Count: {demand_100_mask.sum()}")
    print(f"       Mean Prediction: {preds_100.mean():.4f}")
    print(f"       Residuals: Mean={(y_100 - preds_100).mean():.4f}")
else:
    print("  3. No demand==1.0 rows in val.")

print(f"  4. Underprediction decreased? Mean Pred shift (Global): {best_cal_pred.mean() - hw_pred_va.mean():.6f}")
extremes_mask = hw_pred_va > 0.6
if extremes_mask.sum() > 0:
    print(f"  5. Calibration effect on extremes (pred>0.6): Shift = {best_cal_pred[extremes_mask].mean() - hw_pred_va[extremes_mask].mean():.6f}")

# [8] & [9] Final Training and Save Submission
print("\n[8] Final Processing & Save Submission...")

X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49'])
z_hw_full = hw_target_transform(hw_train_proc['demand'])
X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

cat_final_params = cat_params.copy()
cat_final_params['iterations'] = best_iter_cat
cat_final_params.pop('early_stopping_rounds', None)
cat_final = CatBoostRegressor(**cat_final_params)
cat_final.fit(X_hw_full, z_hw_full, verbose=False)

z_hw_te = cat_final.predict(X_hw_test)
hw_pred_te = hw_target_inv_transform(z_hw_te)

# Apply Piecewise Calibration
hw_test_cal = np.zeros_like(hw_pred_te)
m1_te = hw_pred_te < best_params['t1']
m2_te = (hw_pred_te >= best_params['t1']) & (hw_pred_te < best_params['t2'])
m3_te = hw_pred_te >= best_params['t2']

hw_test_cal[m1_te] = hw_pred_te[m1_te] ** best_params['g1']
hw_test_cal[m2_te] = hw_pred_te[m2_te] ** best_params['g2']
hw_test_cal[m3_te] = hw_pred_te[m3_te] ** best_params['g3']
hw_test_cal = np.clip(hw_test_cal, 0, 1)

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
    test_preds_combined[idx_map_te[idx]] = hw_test_cal[i]
for i, idx in enumerate(nh_test_indices):
    test_preds_combined[idx_map_te[idx]] = nh_test_pred[i]

submission = pd.DataFrame({
    'Index': test_orig['Index'],
    'demand': test_preds_combined
})

assert submission.shape == (41778, 2)
assert list(submission.columns) == ["Index", "demand"]
assert submission["Index"].equals(test_orig["Index"])

submission.to_csv(r'd:\gridathon\submission_piecewise_calibrated.csv', index=False)

# [10] Final Report
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Best Thresholds:              T1={best_params['t1']:.2f}, T2={best_params['t2']:.2f}")
print(f"  Best Gammas:                  G1={best_params['g1']:.2f}, G2={best_params['g2']:.2f}, G3={best_params['g3']:.2f}")
print(f"  Highway Blended R2 (Pre-Cal): {r2_score(y_hw_va, hw_pred_va):.6f}")
print(f"  Highway Blended R2 (Post-Cal):{best_r2:.6f}")
print(f"  Non-Highway R2:               {nh_r2:.6f}")
print("-" * 40)
print(f"  Combined Final R2:            {combined_val_r2:.6f}")
print(f"  Submission Shape:             {submission.shape}")
print("=" * 80)
