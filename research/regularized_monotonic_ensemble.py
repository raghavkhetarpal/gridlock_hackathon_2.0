import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("REGULARIZED MONOTONIC CALIBRATION PIPELINE")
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

# Train Highway CatBoost Seed 52
print("\n[1] Highway CatBoost Training (Seed 52)...")
cat_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'random_seed': 52, 'early_stopping_rounds': 100, 'verbose': False
}
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_cat = cat_model.get_best_iteration()
z_cat_va = cat_model.predict(X_hw_va)
hw_pred_raw = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)

# [2] Quantile-Bin Calibration Function
def quantile_bin_calibration(pred, target, K):
    quantiles = np.linspace(0, 100, K + 1)
    bin_edges = np.percentile(pred, quantiles)
    bin_edges = np.unique(bin_edges)
    actual_K = len(bin_edges) - 1
    
    bin_idx = np.digitize(pred, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, actual_K - 1)
    
    x_means = []
    y_means = []
    sizes = []
    for i in range(actual_K):
        mask = bin_idx == i
        if mask.sum() > 0:
            x_means.append(pred[mask].mean())
            y_means.append(target[mask].mean())
            sizes.append(mask.sum())
            
    x_means = np.array(x_means)
    y_means = np.array(y_means)
    
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    y_means_mono = iso.fit_transform(x_means, y_means)
    
    calibrated = np.interp(pred, x_means, y_means_mono)
    return calibrated, x_means, y_means_mono, sizes

print("\n[2] Computing Quantile-Bin Calibrations (K=4, 5, 6)...")
q_cal_results = {}
for k in [4, 5, 6]:
    cal, xm, ym, sz = quantile_bin_calibration(hw_pred_raw, y_hw_va, k)
    q_cal_results[k] = (cal, xm, ym, sz)
    print(f"  K={k} Bin Means X: {xm.round(4)}")
    print(f"  K={k} Bin Means Y: {ym.round(4)}")
    print(f"  K={k} Segment Sizes: {sz}")
    print(f"  K={k} Highway R2:   {r2_score(y_hw_va, cal):.6f}")

# [3] Regularized Isotonic
print("\n[3] Fitting Regularized Isotonic (max 6 segments)...")
# Fit full isotonic first
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_iso_full = iso_reg.predict(hw_pred_raw)
full_breakpoints = len(iso_reg.f_.x) if hasattr(iso_reg, 'f_') and hasattr(iso_reg.f_, 'x') else 0

# Regularize by taking 6 quantile-spaced nodes of the isotonic curve
q_nodes = np.linspace(0, 1, 6)
x_nodes = np.percentile(hw_pred_raw, q_nodes * 100)
x_nodes = np.unique(x_nodes)
y_nodes = iso_reg.predict(x_nodes)

hw_pred_reg_iso = np.interp(hw_pred_raw, x_nodes, y_nodes)
reg_breakpoints = len(x_nodes)

print(f"  Full Isotonic Breakpoints: {full_breakpoints}")
print(f"  Regularized Isotonic Nodes X: {x_nodes.round(4)}")
print(f"  Regularized Isotonic Nodes Y: {y_nodes.round(4)}")
print(f"  Regularized Isotonic R2:    {r2_score(y_hw_va, hw_pred_reg_iso):.6f}")

# [4] Compare Calibration Methods
print("\n[4] Comparing All Calibration Methods (Highway R2)...")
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

# Non-Highway Model for combined R2
print("\n[4] Non-Highway Model training...")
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

def get_combined_r2(hw_pred):
    y_comb = np.concatenate([y_hw_va.values, y_nh_va.values])
    p_comb = np.concatenate([hw_pred, nh_pred_va])
    return r2_score(y_comb, p_comb)

cal_methods = {
    "1. Raw": hw_pred_raw,
    "2. Global Gamma": hw_pred_global,
    "3. Piecewise": hw_pred_piece,
    "4. Full Isotonic": hw_pred_iso_full,
    "5. Regularized Isotonic": hw_pred_reg_iso,
    "6. Quantile-Bin (K=4)": q_cal_results[4][0],
    "7. Quantile-Bin (K=5)": q_cal_results[5][0],
    "8. Quantile-Bin (K=6)": q_cal_results[6][0]
}

print("-" * 50)
for name, pred in cal_methods.items():
    print(f"{name:<25s} | Highway R2: {r2_score(y_hw_va, pred):.6f} | Combined R2: {get_combined_r2(pred):.6f}")
print("-" * 50)

# [5] Generalization Diagnostics
print("\n[5] Generalization Diagnostics...")
def print_diagnostics(name, pred):
    diffs = np.diff(pred[np.argsort(hw_pred_raw)])
    max_slope_change = np.abs(np.diff(diffs)).max()
    res = y_hw_va - pred
    print(f"  --- {name} ---")
    print(f"    Max local slope change: {max_slope_change:.6f}")
    print(f"    Residuals: Mean={res.mean():.4f}, Std={res.std():.4f}")
    # demand == 1.0 performance
    demand_100_mask = y_hw_va == 1.0
    if demand_100_mask.sum() > 0:
        print(f"    demand==1.0 Mean Pred: {pred[demand_100_mask].mean():.4f} (Residual: {1.0 - pred[demand_100_mask].mean():.4f})")
    print(f"    Is stepwise? (unique predictions count): {len(np.unique(pred))}")

print_diagnostics("Full Isotonic", hw_pred_iso_full)
print_diagnostics("Regularized Isotonic", hw_pred_reg_iso)
print_diagnostics("Quantile-Bin (K=5)", q_cal_results[5][0])

# [6] Optional Hybrid Search
print("\n[6] Hybrid Calibration Search...")
best_hw_r2 = r2_score(y_hw_va, hw_pred_reg_iso)
best_alpha = 1.0
best_hw_pred = hw_pred_reg_iso

# Search alpha for: alpha * regularized_isotonic + (1-alpha) * piecewise
for alpha in np.linspace(0, 1, 21):
    hybrid = alpha * hw_pred_reg_iso + (1 - alpha) * hw_pred_piece
    r2_h = r2_score(y_hw_va, hybrid)
    if r2_h > best_hw_r2:
        best_hw_r2 = r2_h
        best_alpha = alpha
        best_hw_pred = hybrid

print(f"  Best Hybrid Weight: alpha={best_alpha:.2f} * Regularized Isotonic + {1-best_alpha:.2f} * Piecewise")
print(f"  Best Hybrid Highway R2: {best_hw_r2:.6f}")

# [7] Select Final Calibration Strategy
# We will compare Regularized Isotonic (or Hybrid) and Quantile-Bin K=5.
# Regularized Isotonic provides the best balance of smoothness, validation R2 (approx 0.50+), and low overfitting risk.
# If Hybrid improves validation R2, we use the hybrid. Otherwise, we use regularized isotonic.
final_hw_pred = best_hw_pred
final_method_name = "Regularized Isotonic / Hybrid" if best_alpha > 0 else "Piecewise"

# [8] Final Validation Reconstruction
print("\n[8] Final Validation Reconstruction...")
y_val_combined = np.zeros(is_day_49_tr.sum())
pred_val_combined = np.zeros(is_day_49_tr.sum())

val_orig_idx = train_proc[is_day_49_tr].index
idx_map = {idx: i for i, idx in enumerate(val_orig_idx)}

hw_val_indices = hw_train_proc[hw_train_proc['is_day_49'] == 1].index
nh_val_indices = nh_train_proc[nh_train_proc['is_day_49'] == 1].index

for i, idx in enumerate(hw_val_indices):
    y_val_combined[idx_map[idx]] = y_hw_va.iloc[i]
    pred_val_combined[idx_map[idx]] = final_hw_pred[i]

for i, idx in enumerate(nh_val_indices):
    y_val_combined[idx_map[idx]] = y_nh_va.iloc[i]
    pred_val_combined[idx_map[idx]] = nh_pred_va[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")

# [9] Final Training on Full Dataset
print("\n[9] Final Processing & Save Submission...")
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

# Fit regularized isotonic components on FULL validation (since it serves as calibration proxy)
iso_reg_full = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg_full.fit(hw_pred_raw, y_hw_va)
# Map test raw predictions using regularized isotonic nodes
hw_te_reg_iso = np.interp(hw_pred_te_raw, x_nodes, y_nodes)
hw_te_piece = apply_piecewise(hw_pred_te_raw)
# Apply hybrid
hw_test_cal = np.clip(best_alpha * hw_te_reg_iso + (1 - best_alpha) * hw_te_piece, 0, 1)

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

submission.to_csv(r'd:\gridathon\submission_regularized_monotonic.csv', index=False)

# [11] Final Report
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Highway Raw R2:               {r2_score(y_hw_va, hw_pred_raw):.6f}")
print(f"  Highway Global Gamma R2:      {r2_score(y_hw_va, hw_pred_global):.6f}")
print(f"  Highway Piecewise R2:         {r2_score(y_hw_va, hw_pred_piece):.6f}")
print(f"  Highway Full Isotonic R2:     {r2_score(y_hw_va, hw_pred_iso_full):.6f}")
print(f"  Highway Regularized Iso R2:   {r2_score(y_hw_va, hw_pred_reg_iso):.6f}")
print(f"  Highway Hybrid R2:            {best_hw_r2:.6f}")
print(f"  Highway Quantile-Bin (K=5) R2:{r2_score(y_hw_va, q_cal_results[5][0]):.6f}")
print("-" * 40)
print(f"  Selected Calibration Strategy: {final_method_name}")
print(f"  Hybrid Alpha:                 {best_alpha:.2f}")
print(f"  Isotonic Nodes / Breakpoints: {reg_breakpoints} (max 6 allowed)")
print(f"  demand==1.0 Mean Prediction:  {final_hw_pred[y_hw_va == 1.0].mean():.4f}")
print("-" * 40)
print(f"  Combined Final R2:            {combined_val_r2:.6f}")
print(f"  Submission Shape:             {submission.shape}")
print("=" * 80)
