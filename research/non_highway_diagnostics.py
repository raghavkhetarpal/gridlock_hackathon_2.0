import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("NON-HIGHWAY MODEL DIAGNOSTICS")
print("=" * 80)

# [1] Load Data
print("\n[1] Loading data...")
train_raw = pd.read_csv(r'd:\gridathon\dataset\train.csv')
train_raw.columns = train_raw.columns.str.strip().str.lower().str.replace(' ', '_')

train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')

bad_feats = [
    'demand_lag_day48', 'geohash_time_mean_demand', 'geohash_hour_mean', 
    'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean',
    'geo_timestamp_mean', 'geo_timestamp_std', 'roadtype_timestamp_mean', 'timestamp_mean',
    'geo_l5_hour_mean', 'hour_mean', 'geo_hour_count', 'geo_l5_hour_count'
]
train_proc = train_proc.drop(columns=[c for c in bad_feats if c in train_proc.columns])

# Align raw variables
train_proc['roadtype_raw'] = train_raw['roadtype']

is_day_49_tr = train_proc['is_day_49'] == 1
is_day_48_tr = train_proc['is_day_49'] == 0

is_hw_tr = train_proc['roadtype_Highway'] == 1

hw_train_proc = train_proc[is_hw_tr].copy()
nh_train_proc = train_proc[~is_hw_tr].copy()

# Add interaction features for Highway
hw_train_proc['lanes_x_large'] = hw_train_proc['numberoflanes'] * hw_train_proc['largevehicles_allowed']
hw_train_proc['lat_x_lon'] = hw_train_proc['latitude'] * hw_train_proc['longitude']
hw_train_proc['highway_x_max'] = hw_train_proc['roadtype_Highway'] * hw_train_proc['is_max_demand']

# Highway Model Setup
def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

y_hw = hw_train_proc['demand']
z_hw = hw_target_transform(y_hw)

X_hw_tr = hw_train_proc[hw_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49', 'roadtype_raw'])
z_hw_tr = z_hw[hw_train_proc['is_day_49'] == 0]
X_hw_va = hw_train_proc[hw_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49', 'roadtype_raw'])
y_hw_va = y_hw[hw_train_proc['is_day_49'] == 1]
z_hw_va = z_hw[hw_train_proc['is_day_49'] == 1]

# Non-Highway Model Setup
y_nh = nh_train_proc['demand']
X_nh_tr = nh_train_proc[nh_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49', 'roadtype_raw'])
y_nh_tr = y_nh[nh_train_proc['is_day_49'] == 0]
X_nh_va = nh_train_proc[nh_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49', 'roadtype_raw'])
y_nh_va = y_nh[nh_train_proc['is_day_49'] == 1]

# Keep a raw reference for validation slices
nh_val_raw = nh_train_proc[nh_train_proc['is_day_49'] == 1][['roadtype_raw', 'demand']].copy()

print("  Training Highway CatBoost...")
cat_model = CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
z_cat_va = cat_model.predict(X_hw_va)
hw_pred_raw = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)

# Apply Isotonic Regression
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_cal = iso_reg.predict(hw_pred_raw)

print("  Training Non-Highway XGBoost...")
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

nh_val_raw['pred'] = nh_pred_va

# [2] Print Main R2 Scores
print("\n" + "=" * 80)
print("1. MAIN REGIME R2 SCORES (DAY 49 VALIDATION)")
print("=" * 80)
hw_r2 = r2_score(y_hw_va, hw_pred_cal)
nh_r2 = r2_score(y_nh_va, nh_pred_va)
print(f"  Highway Validation R2:     {hw_r2:.6f}")
print(f"  Non-Highway Validation R2: {nh_r2:.6f}")

# [3] Non-Highway Slices
print("\n" + "=" * 80)
print("2. NON-HIGHWAY SUB-GROUP ANALYSIS")
print("=" * 80)

# Unique RoadType values (excluding Highway)
print("\n--- By RoadType ---")
print(f"{'RoadType':<25s} | {'Row Count':<10s} | {'R2 Score':<10s}")
print("-" * 52)
for rt in nh_val_raw['roadtype_raw'].unique():
    sub = nh_val_raw[nh_val_raw['roadtype_raw'] == rt]
    cnt = len(sub)
    if cnt < 2:
        r2 = np.nan
    else:
        r2 = r2_score(sub['demand'], sub['pred'])
    print(f"{str(rt):<25s} | {cnt:<10d} | {r2:>10.6f}")
print("-" * 52)

# High vs Low demand (threshold = 0.7)
nh_val_raw['demand_group'] = np.where(nh_val_raw['demand'] > 0.7, 'High Demand (> 0.7)', 'Low Demand (<= 0.7)')
print("\n--- By Demand Level ---")
print(f"{'Demand Level':<25s} | {'Row Count':<10s} | {'R2 Score':<10s}")
print("-" * 52)
for dg in nh_val_raw['demand_group'].unique():
    sub = nh_val_raw[nh_val_raw['demand_group'] == dg]
    cnt = len(sub)
    if cnt < 2:
        r2 = np.nan
    else:
        r2 = r2_score(sub['demand'], sub['pred'])
    print(f"{dg:<25s} | {cnt:<10d} | {r2:>10.6f}")
print("-" * 52)

# [4] Model Details
print("\n" + "=" * 80)
print("3. NON-HIGHWAY MODEL DETAILS")
print("=" * 80)
print(f"  Model Type:             XGBoost Regressor")
print(f"  Best Iteration (trees): {nh_xgb_best}")
print("  Hyperparameters:")
for k, v in nh_xgb.get_params().items():
    if k in ['learning_rate', 'max_depth', 'subsample', 'colsample_bytree', 'min_child_weight', 'gamma', 'reg_alpha', 'reg_lambda']:
        print(f"    {k:<20s}: {v}")

# Feature Importances
importances = nh_xgb.feature_importances_
feat_imp = pd.Series(importances, index=X_nh_tr.columns).sort_values(ascending=False)
print("\n  Top 10 Feature Importances:")
print("-" * 45)
print(f"{'Feature Name':<30s} | {'Importance':<10s}")
print("-" * 45)
for feat, imp in feat_imp.head(10).items():
    print(f"{feat:<30s} | {imp:>10.6f}")
print("-" * 45)
