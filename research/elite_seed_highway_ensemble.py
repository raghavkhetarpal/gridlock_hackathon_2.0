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
print("ELITE-SEED HIGHWAY ENSEMBLE PIPELINE")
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

# [2] Elite Highway CatBoost Seeds
elite_seeds = [52, 72, 82]
print(f"\n[2] Elite Highway CatBoost Training (Seeds: {elite_seeds})...")

cat_preds_va = []
cat_test_preds = []

X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49'])
z_hw_full = hw_target_transform(hw_train_proc['demand'])
X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

for seed in elite_seeds:
    print(f"\n  --- SEED {seed} ---")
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
    
    cat_final_params = cat_params.copy()
    cat_final_params['iterations'] = best_iter_cat
    cat_final_params.pop('early_stopping_rounds', None)
    cat_final = CatBoostRegressor(**cat_final_params)
    cat_final.fit(X_hw_full, z_hw_full, verbose=False)
    
    z_cat_te = cat_final.predict(X_hw_test)
    y_cat_te = hw_target_inv_transform(z_cat_te)
    cat_test_preds.append(y_cat_te)

# [3] Optimize Elite-Seed Weights
print("\n[3] Optimizing Elite-Seed Weights...")
preds_arr = np.column_stack(cat_preds_va)

def obj(w): return -r2_score(y_hw_va, np.dot(preds_arr, w))
res = minimize(obj, [1.0/3.0]*3, bounds=[(0, 1)]*3, constraints={'type': 'eq', 'fun': lambda w: 1 - sum(w)})
opt_w = res.x
hw_ens_pred = np.dot(preds_arr, opt_w)
hw_ens_r2 = r2_score(y_hw_va, hw_ens_pred)

print(f"  Optimized Seed Weights: {opt_w.round(4)}")
print(f"  Blended Highway R2 (Pre-Calibration): {hw_ens_r2:.6f}")

# [4] Calibration
print("\n[4] Highway Prediction Calibration...")
best_gamma = 1.0
best_cal_r2 = hw_ens_r2

gammas = np.linspace(0.90, 1.10, 21)
for g in gammas:
    cal_pred = np.clip(hw_ens_pred ** g, 0, 1)
    cal_r2 = r2_score(y_hw_va, cal_pred)
    if cal_r2 > best_cal_r2:
        best_cal_r2 = cal_r2
        best_gamma = g

print(f"  Best Calibration Gamma: {best_gamma:.4f}")
print(f"  Blended Highway R2 (Post-Calibration): {best_cal_r2:.6f}")
print(f"  Calibration Lift: {best_cal_r2 - hw_ens_r2:.6f}")

hw_final_val_pred = np.clip(hw_ens_pred ** best_gamma, 0, 1)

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
    pred_val_combined[pos] = hw_final_val_pred[i]

for i, idx in enumerate(nh_val_indices):
    pos = idx_map[idx]
    y_val_combined[pos] = y_nh_va.iloc[i]
    pred_val_combined[pos] = nh_pred_va[i]

combined_val_r2 = r2_score(y_val_combined, pred_val_combined)
print(f"  *** Combined Final Validation R2: {combined_val_r2:.6f} ***")
print(f"  Comparison vs previous 0.850123 baseline: {combined_val_r2 - 0.850123:.6f}")

# [7] Diagnostics
print("\n[7] Diagnostics...")
corrs = np.corrcoef(preds_arr.T)
print("  1. Elite Seed Correlations:")
print(corrs)
print(f"  2. Optimized Seed Weights: {opt_w.round(4)}")
print(f"  3. Calibration Gamma: {best_gamma:.2f}")

hw_res = y_hw_va - hw_final_val_pred
print(f"  4. Highway Residuals: Mean={hw_res.mean():.4f}, Std={hw_res.std():.4f}, MaxAbs={hw_res.abs().max():.4f}")

demand_100_mask = y_val_combined == 1.0
if demand_100_mask.sum() > 0:
    preds_100 = pred_val_combined[demand_100_mask]
    y_100 = y_val_combined[demand_100_mask]
    r2_100 = r2_score(y_100, preds_100)
    print(f"  5. demand==1.0 Performance:")
    print(f"     Count: {demand_100_mask.sum()}")
    print(f"     Mean Prediction: {preds_100.mean():.4f}")
    print(f"     Residuals: Mean={(y_100 - preds_100).mean():.4f}")
else:
    print("  5. No demand==1.0 rows in val.")

print(f"  6. Calibration reduced underprediction? Mean Pred shift: {hw_final_val_pred.mean() - hw_ens_pred.mean():.6f}")

# [8] & [9] Final Training and Save Submission
print("\n[8] Final Processing & Save Submission...")

test_preds_arr = np.column_stack(cat_test_preds)
hw_test_ens = np.dot(test_preds_arr, opt_w)
hw_test_ens = np.clip(hw_test_ens ** best_gamma, 0, 1)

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

submission.to_csv(r'd:\gridathon\submission_elite_seed_highway.csv', index=False)

# [10] Final Report
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print("  Individual Elite Seed R2 (CatBoost):")
for i, s in enumerate(elite_seeds): print(f"    Seed {s}: {r2_score(y_hw_va, cat_preds_va[i]):.6f}")
print("-" * 40)
print(f"  Optimized Seed Weights:       {opt_w.round(4)}")
print(f"  Highway Blended R2 (Pre-Cal): {hw_ens_r2:.6f}")
print(f"  Calibration Gamma:            {best_gamma:.2f}")
print(f"  Highway Blended R2 (Post-Cal):{best_cal_r2:.6f}")
print(f"  Non-Highway R2:               {nh_r2:.6f}")
print("-" * 40)
print(f"  Combined Final R2:            {combined_val_r2:.6f}")
print(f"  Submission Shape:             {submission.shape}")
print("=" * 80)
