import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("TESTING PEAK CORRECTION FOR HIGHWAY")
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

# Fit Isotonic
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_iso = iso_reg.predict(hw_pred_raw)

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

y_comb = np.concatenate([y_hw_va.values, y_nh_va.values])

alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
best_r2 = 0.875070
best_alpha = None
best_hw_pred = None

print("\n[2] Testing Alpha Corrections...")
print("-" * 75)
print(f"{'Alpha':<6s} | {'Mean Pred for High (>0.7)':<25s} | {'Highway R2':<12s} | {'Overall R2':<12s}")
print("-" * 75)

for alpha in alphas:
    # Compute smoothing factor and corrected predictions
    smoothing_factor = np.clip((hw_pred_iso - 0.70) / 0.30, 0, 1)
    corrected = np.where(hw_pred_iso > 0.70, hw_pred_iso + alpha * 0.13 * smoothing_factor, hw_pred_iso)
    corrected = np.clip(corrected, 0, 1)
    
    # Calculate mean predicted demand for actual high rows (y_hw_va > 0.7)
    high_rows = y_hw_va > 0.7
    mean_pred_high = corrected[high_rows].mean()
    
    hw_r2 = r2_score(y_hw_va, corrected)
    p_comb = np.concatenate([corrected, nh_pred_va])
    overall_r2 = r2_score(y_comb, p_comb)
    
    print(f"{alpha:<6.1f} | {mean_pred_high:<25.6f} | {hw_r2:.6f}     | {overall_r2:.6f}")
    
    if overall_r2 > best_r2:
        best_r2 = overall_r2
        best_alpha = alpha
        best_hw_pred = corrected

print("-" * 75)

if best_alpha is not None:
    print(f"\nSAVED with alpha={best_alpha}, new R²={best_r2:.6f}")
    
    # Retrain on full dataset
    print("\nRetraining and generating new submission...")
    X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49', 'weather_raw', 'timestamp_raw'])
    z_hw_full = hw_target_transform(hw_train_proc['demand'])
    X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

    cat_final = CatBoostRegressor(iterations=best_iter_cat, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, verbose=False)
    cat_final.fit(X_hw_full, z_hw_full)
    z_hw_te = cat_final.predict(X_hw_test)
    hw_pred_te_raw = np.clip(hw_target_inv_transform(z_hw_te), 0, 1)
    
    # Apply Isotonic Regression
    hw_test_cal = np.clip(iso_reg.predict(hw_pred_te_raw), 0, 1)
    
    # Apply peak correction
    sf_te = np.clip((hw_test_cal - 0.70) / 0.30, 0, 1)
    hw_test_corrected = np.where(hw_test_cal > 0.70, hw_test_cal + best_alpha * 0.13 * sf_te, hw_test_cal)
    hw_test_corrected = np.clip(hw_test_corrected, 0, 1)

    X_nh_full = nh_train_proc.drop(columns=['demand', 'is_day_49', 'weather_raw', 'timestamp_raw'])
    y_nh_full = nh_train_proc['demand']
    X_nh_test = nh_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

    nh_xgb_final = xgb.XGBRegressor(n_estimators=nh_xgb_best, learning_rate=0.05, max_depth=6, subsample=0.8,
                                    colsample_bytree=0.8, min_child_weight=5, gamma=0.1, reg_alpha=0.1,
                                    reg_lambda=1.0, random_state=42, n_jobs=-1, tree_method='hist')
    nh_xgb_final.fit(X_nh_full, y_nh_full, verbose=False)
    nh_test_pred = np.clip(nh_xgb_final.predict(X_nh_test), 0, 1)

    test_preds_combined = np.zeros(len(test_orig))
    test_orig_idx = test_proc.index
    hw_test_indices = hw_test_proc.index
    nh_test_indices = nh_test_proc.index
    idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}

    for i, idx in enumerate(hw_test_indices):
        test_preds_combined[idx_map_te[idx]] = hw_test_corrected[i]
    for i, idx in enumerate(nh_test_indices):
        test_preds_combined[idx_map_te[idx]] = nh_test_pred[i]

    submission = pd.DataFrame({
        'Index': test_orig['Index'],
        'demand': test_preds_combined
    })

    assert submission.shape == (41778, 2)
    assert list(submission.columns) == ["Index", "demand"]
    assert submission["Index"].equals(test_orig["Index"])

    submission.to_csv(r'd:\gridathon\submission_blended_final.csv', index=False)
    print("  Saved submission_blended_final.csv")
else:
    print("\nNO CHANGE")
