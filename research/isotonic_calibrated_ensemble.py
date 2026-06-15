import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ISOTONIC CALIBRATED ENSEMBLE PIPELINE")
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
hw_pred_raw = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)

# Fit Isotonic Regression
print("\n[2] Fitting Isotonic Calibration...")
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_iso = iso_reg.predict(hw_pred_raw)

# [3] Compare Calibration Methods
print("\n[3] Comparing Calibration Methods...")
hw_pred_global = np.clip(hw_pred_raw ** 0.90, 0, 1)

def apply_piecewise(pred):
    cal = np.zeros_like(pred)
    m1 = pred < 0.5
    m2 = (pred >= 0.5) & (pred < 0.6)
    m3 = pred >= 0.6
    cal[m1] = pred[m1] ** 0.90
    cal[m2] = pred[m2] ** 0.85
    cal[m3] = pred[m3] ** 0.80
    return np.clip(cal, 0, 1)

hw_pred_piece = apply_piecewise(hw_pred_raw)

r2_raw = r2_score(y_hw_va, hw_pred_raw)
r2_global = r2_score(y_hw_va, hw_pred_global)
r2_piece = r2_score(y_hw_va, hw_pred_piece)
r2_iso = r2_score(y_hw_va, hw_pred_iso)

print(f"  Highway Raw R2:        {r2_raw:.6f}")
print(f"  Highway Global R2:     {r2_global:.6f}")
print(f"  Highway Piecewise R2:  {r2_piece:.6f}")
print(f"  Highway Isotonic R2:   {r2_iso:.6f}")

# Non-Highway Model (need this to compute combined R2)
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

def get_combined_r2(hw_pred):
    y_comb = np.concatenate([y_hw_va.values, y_nh_va.values])
    p_comb = np.concatenate([hw_pred, nh_pred_va])
    return r2_score(y_comb, p_comb)

print(f"  Combined Raw R2:       {get_combined_r2(hw_pred_raw):.6f}")
print(f"  Combined Global R2:    {get_combined_r2(hw_pred_global):.6f}")
print(f"  Combined Piecewise R2: {get_combined_r2(hw_pred_piece):.6f}")
print(f"  Combined Isotonic R2:  {get_combined_r2(hw_pred_iso):.6f}")

# [4] Overfitting Control / Isotonic Diagnostics
print("\n[4] Isotonic Diagnostics...")
n_breakpoints = len(iso_reg.f_.x) if hasattr(iso_reg, 'f_') and hasattr(iso_reg.f_, 'x') else 'Unknown'
print(f"  Number of breakpoints: {n_breakpoints}")

# [6] Optional Hybrid Calibration
print("\n[6] Hybrid Calibration Search...")
best_hw_r2 = r2_iso
best_w = 1.0
best_hw_pred = hw_pred_iso

for w in np.linspace(0, 1, 21):
    hybrid = w * hw_pred_iso + (1 - w) * hw_pred_piece
    r2_h = r2_score(y_hw_va, hybrid)
    if r2_h > best_hw_r2:
        best_hw_r2 = r2_h
        best_w = w
        best_hw_pred = hybrid

print(f"  Best Hybrid Weight (w * Isotonic + (1-w) * Piecewise): w = {best_w:.2f}")
print(f"  Best Hybrid Highway R2: {best_hw_r2:.6f}")

# [7] Final Validation Reconstruction
print("\n[7] Final Validation Reconstruction...")
y_val_combined = np.zeros(is_day_49_tr.sum())
pred_val_combined = np.zeros(is_day_49_tr.sum())

val_orig_idx = train_proc[is_day_49_tr].index
idx_map = {idx: i for i, idx in enumerate(val_orig_idx)}

hw_val_indices = hw_train_proc[hw_train_proc['is_day_49'] == 1].index
nh_val_indices = nh_train_proc[nh_train_proc['is_day_49'] == 1].index

for i, idx in enumerate(hw_val_indices):
    y_val_combined[idx_map[idx]] = y_hw_va.iloc[i]
    pred_val_combined[idx_map[idx]] = best_hw_pred[i]

for i, idx in enumerate(nh_val_indices):
    y_val_combined[idx_map[idx]] = y_nh_va.iloc[i]
    pred_val_combined[idx_map[idx]] = nh_pred_va[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")
print(f"  Comparison vs previous 0.859802 baseline: {combined_val_r2 - 0.859802:.6f}")

# [5] Residual Diagnostics
print("\n[5] Residual Diagnostics...")
hw_res_cal = y_hw_va - best_hw_pred
def get_mean_res_cal(mask): return hw_res_cal[mask].mean() if mask.sum() > 0 else 0.0

print(f"  1. Highway Residuals: Mean={hw_res_cal.mean():.4f}, Std={hw_res_cal.std():.4f}")
print("  2. Residuals by Prediction Bucket:")
print(f"       0.0 - 0.2: {get_mean_res_cal((best_hw_pred >= 0.0) & (best_hw_pred < 0.2)):.4f}")
print(f"       0.2 - 0.4: {get_mean_res_cal((best_hw_pred >= 0.2) & (best_hw_pred < 0.4)):.4f}")
print(f"       0.4 - 0.6: {get_mean_res_cal((best_hw_pred >= 0.4) & (best_hw_pred < 0.6)):.4f}")
print(f"       0.6 - 0.8: {get_mean_res_cal((best_hw_pred >= 0.6) & (best_hw_pred < 0.8)):.4f}")
print(f"       0.8 - 1.0: {get_mean_res_cal(best_hw_pred >= 0.8):.4f}")

demand_100_mask = y_val_combined == 1.0
if demand_100_mask.sum() > 0:
    preds_100 = pred_val_combined[demand_100_mask]
    y_100 = y_val_combined[demand_100_mask]
    print(f"  3. demand==1.0 Performance:")
    print(f"       Count: {demand_100_mask.sum()}")
    print(f"       Mean Prediction: {preds_100.mean():.4f}")
    print(f"       Residuals: Mean={(y_100 - preds_100).mean():.4f}")

print(f"  4. Isotonic/Hybrid reduced underprediction? Mean Pred shift: {best_hw_pred.mean() - hw_pred_raw.mean():.6f}")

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
hw_pred_te_raw = hw_target_inv_transform(z_hw_te)

# Apply Hybrid Calibration
hw_pred_te_iso = iso_reg.predict(hw_pred_te_raw)
hw_pred_te_piece = apply_piecewise(hw_pred_te_raw)
hw_test_cal = np.clip(best_w * hw_pred_te_iso + (1 - best_w) * hw_pred_te_piece, 0, 1)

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

submission.to_csv(r'd:\gridathon\submission_isotonic_calibrated.csv', index=False)

# [10] Final Report
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Highway Raw R2:               {r2_raw:.6f}")
print(f"  Highway Global R2:            {r2_global:.6f}")
print(f"  Highway Piecewise R2:         {r2_piece:.6f}")
print(f"  Highway Isotonic R2:          {r2_iso:.6f}")
print(f"  Highway Hybrid R2:            {best_hw_r2:.6f}")
print("-" * 40)
print(f"  Best Hybrid Weight:           {best_w:.2f} Isotonic")
print(f"  Isotonic Breakpoints:         {n_breakpoints}")
print(f"  demand==1.0 Mean Pred:        {preds_100.mean():.4f}")
print("-" * 40)
print(f"  Combined Final R2:            {combined_val_r2:.6f}")
print(f"  Submission Shape:             {submission.shape}")
print("=" * 80)
