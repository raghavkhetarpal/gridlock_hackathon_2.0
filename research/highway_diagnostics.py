import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HIGHWAY DIAGNOSTICS & SUB-GROUP ANALYSIS")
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
train_proc['weather_raw'] = train_raw['weather']
train_proc['timestamp_raw'] = train_raw['timestamp']

is_day_49_tr = train_proc['is_day_49'] == 1
is_day_48_tr = train_proc['is_day_49'] == 0

is_hw_tr = train_proc['roadtype_Highway'] == 1

hw_train_proc = train_proc[is_hw_tr].copy()

# Add interaction features
hw_train_proc['lanes_x_large'] = hw_train_proc['numberoflanes'] * hw_train_proc['largevehicles_allowed']
hw_train_proc['lat_x_lon'] = hw_train_proc['latitude'] * hw_train_proc['longitude']
hw_train_proc['highway_x_max'] = hw_train_proc['roadtype_Highway'] * hw_train_proc['is_max_demand']

def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

y_hw = hw_train_proc['demand']
z_hw = hw_target_transform(y_hw)

# Splitting Train / Val
X_hw_tr = hw_train_proc[hw_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49', 'weather_raw', 'timestamp_raw'])
z_hw_tr = z_hw[hw_train_proc['is_day_49'] == 0]
y_hw_tr = y_hw[hw_train_proc['is_day_49'] == 0]

X_hw_va = hw_train_proc[hw_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49', 'weather_raw', 'timestamp_raw'])
z_hw_va = z_hw[hw_train_proc['is_day_49'] == 1]
y_hw_va = y_hw[hw_train_proc['is_day_49'] == 1]

# Store sub-group variables for validation rows
val_groups = hw_train_proc[hw_train_proc['is_day_49'] == 1][['numberoflanes', 'weather_raw', 'timestamp_raw']].copy()
val_groups['demand'] = y_hw_va

# Train CatBoost Seed 52
print("  Training Highway CatBoost (Seed 52)...")
cat_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'random_seed': 52, 'early_stopping_rounds': 100, 'verbose': False
}
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
z_cat_va = cat_model.predict(X_hw_va)
hw_pred_raw = np.clip(hw_target_inv_transform(z_cat_va), 0, 1)

# Fit and Apply Isotonic Calibration
print("  Applying Isotonic Calibration...")
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_iso = iso_reg.predict(hw_pred_raw)

# Add predictions to validation df
val_groups['pred'] = hw_pred_iso

# Parse hour and create peak feature
val_groups['hour'] = val_groups['timestamp_raw'].astype(str).str.split(':').str[0].astype(int)
val_groups['is_peak'] = val_groups['hour'].isin([7, 8, 9, 10, 17, 18, 19, 20])
val_groups['peak_group'] = val_groups['is_peak'].map({True: 'Peak (7-10am, 5-8pm)', False: 'Off-Peak'})

val_groups['demand_group'] = np.where(val_groups['demand'] > 0.7, 'High Demand (> 0.7)', 'Low Demand (<= 0.7)')

flagged_groups = []

def analyze_and_print_group(group_col, group_name):
    print(f"\n--- Sub-group Analysis: {group_name} ---")
    print("-" * 85)
    print(f"{'Group Value':<25s} | {'Count':<6s} | {'R2 Score':<10s} | {'Mean Actual':<11s} | {'Mean Pred':<9s}")
    print("-" * 85)
    
    unique_vals = val_groups[group_col].unique()
    # Sort unique values for cleaner presentation
    try:
        unique_vals = sorted(unique_vals)
    except:
        pass
        
    for val in unique_vals:
        sub = val_groups[val_groups[group_col] == val]
        cnt = len(sub)
        
        if cnt < 2:
            r2 = np.nan
        else:
            r2 = r2_score(sub['demand'], sub['pred'])
            
        mean_act = sub['demand'].mean()
        mean_pred = sub['pred'].mean()
        
        print(f"{str(val):<25s} | {cnt:<6d} | {r2:>10.4f} | {mean_act:>11.4f} | {mean_pred:>9.4f}")
        
        # Check Flag condition
        if cnt > 50 and (r2 < 0.40 or np.isnan(r2)):
            flagged_groups.append((group_name, str(val), cnt, r2))
    print("-" * 85)

# Run analyses
analyze_and_print_group('numberoflanes', 'NumberOfLanes')
analyze_and_print_group('weather_raw', 'Weather')
analyze_and_print_group('peak_group', 'Peak Hours vs Off-Peak')
analyze_and_print_group('demand_group', 'High vs Low Demand')

# Print Flagged Groups
print("\n" + "=" * 80)
print("FLAGGED GROUPS (Count > 50 & R2 < 0.40)")
print("=" * 80)
if len(flagged_groups) == 0:
    print("  No groups flagged.")
else:
    print(f"{'Sub-group Column':<25s} | {'Value':<25s} | {'Count':<6s} | {'R2 Score':<10s}")
    print("-" * 75)
    for col, val, cnt, r2 in flagged_groups:
        print(f"{col:<25s} | {val:<25s} | {cnt:<6d} | {r2:>10.4f}")
print("=" * 80)
