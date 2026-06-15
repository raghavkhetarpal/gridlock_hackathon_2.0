import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("OPTIMIZING CALIBRATION BLEND WEIGHT")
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
print("  Highway CatBoost Training (Seed 52)...")
cat_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'random_seed': 52, 'early_stopping_rounds': 100, 'verbose': False
}
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_cat = cat_model.get_best_iteration()
z_cat_va = cat_model.predict(X_hw_va)
hw_pred_raw = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)

# Fit Isotonic and Regularized Isotonic
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_iso = iso_reg.predict(hw_pred_raw)

# Regularized Isotonic
q_nodes = np.linspace(0, 1, 6)
x_nodes = np.percentile(hw_pred_raw, q_nodes * 100)
x_nodes = np.unique(x_nodes)
y_nodes = iso_reg.predict(x_nodes)
hw_pred_reg = np.interp(hw_pred_raw, x_nodes, y_nodes)

# Non-Highway Model for combined R2
print("  Non-Highway Model training...")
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

# Optimize alpha to maximize R2 on Day49 Highway validation rows
def objective(alpha):
    blend_hw = alpha * hw_pred_iso + (1 - alpha) * hw_pred_reg
    return -r2_score(y_hw_va, blend_hw)

print("\n[2] Optimizing blend weight...")
res = minimize_scalar(objective, bounds=(0.50, 0.99), method='bounded')
opt_alpha = res.x
opt_hw_r2 = -res.fun

# Calculate R2 at alpha=0.80 for comparison
hw_r2_80 = r2_score(y_hw_va, 0.80 * hw_pred_iso + 0.20 * hw_pred_reg)

y_comb = np.concatenate([y_hw_va.values, y_nh_va.values])
p_comb_opt = np.concatenate([opt_alpha * hw_pred_iso + (1 - opt_alpha) * hw_pred_reg, nh_pred_va])
p_comb_80 = np.concatenate([0.80 * hw_pred_iso + 0.20 * hw_pred_reg, nh_pred_va])

opt_comb_r2 = r2_score(y_comb, p_comb_opt)
comb_r2_80 = r2_score(y_comb, p_comb_80)

print(f"  Optimal alpha value found:        {opt_alpha:.6f}")
print(f"  Highway R2 at optimal alpha:      {opt_hw_r2:.6f}")
print(f"  Highway R2 at alpha=0.80:         {hw_r2_80:.6f}")
print(f"  New overall validation R2:        {opt_comb_r2:.6f}")
print(f"  Previous overall R2 (alpha=0.80): {comb_r2_80:.6f}")

if opt_comb_r2 > 0.874413:
    print("\n[3] Optimal R2 is better than 0.874413. Regenerating submission_blended_final.csv...")
    sub_iso = pd.read_csv(r'd:\gridathon\submission_isotonic_calibrated.csv')
    sub_reg = pd.read_csv(r'd:\gridathon\submission_regularized_monotonic.csv')
    
    assert sub_iso.shape == (41778, 2)
    assert sub_reg.shape == (41778, 2)
    assert sub_iso['Index'].equals(sub_reg['Index'])
    
    final_sub_preds = opt_alpha * sub_iso['demand'] + (1 - opt_alpha) * sub_reg['demand']
    submission = pd.DataFrame({
        'Index': sub_iso['Index'],
        'demand': final_sub_preds
    })
    
    assert submission.shape == (41778, 2)
    assert list(submission.columns) == ["Index", "demand"]
    assert submission["Index"].equals(test_orig["Index"])
    
    submission.to_csv(r'd:\gridathon\submission_blended_final.csv', index=False)
    print("  Saved submission_blended_final.csv with optimal alpha.")
else:
    print("\n[3] Optimal R2 is not higher than 0.874413. Keeping existing submission file unchanged.")
