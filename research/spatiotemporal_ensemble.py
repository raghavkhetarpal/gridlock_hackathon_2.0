import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from scipy.optimize import minimize
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SPATIO-TEMPORAL ENSEMBLE PIPELINE")
print("=" * 80)

# ============================================================
# 1. Load Data
# ============================================================
print("\n[LOAD] Loading data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

train_orig.columns = train_orig.columns.str.strip().str.lower().str.replace(' ', '_')
test_orig.columns = test_orig.columns.str.strip().str.lower().str.replace(' ', '_')

# Parse hour
train_orig['hour'] = train_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)
test_orig['hour'] = test_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)

# Extract geo_l4 and geo_l5
train_orig['geo_l4'] = train_orig['geohash'].str[:4]
train_orig['geo_l5'] = train_orig['geohash'].str[:5]
test_orig['geo_l4'] = test_orig['geohash'].str[:4]
test_orig['geo_l5'] = test_orig['geohash'].str[:5]

# Identify split masks
is_day_48 = train_orig['day'] == 48
is_day_49 = train_orig['day'] == 49

# Clean up previously added weak/redundant features from train_proc/test_proc if they exist
weak_feats = ['demand_lag_day48', 'geohash_time_mean_demand', 'geohash_hour_mean', 
              'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean']
for f in weak_feats:
    if f in train_proc.columns: train_proc = train_proc.drop(columns=[f])
    if f in test_proc.columns: test_proc = test_proc.drop(columns=[f])

# Impute roadtype for keys
train_rt_mode = train_orig[train_orig['roadtype'].notna()].groupby('geohash')['roadtype'].agg(lambda x: x.mode().iloc[0] if len(x)>0 else np.nan)
global_rt_mode = train_orig['roadtype'].mode().iloc[0]

for df in [train_orig, test_orig]:
    mask = df['roadtype'].isnull()
    df.loc[mask, 'roadtype'] = df.loc[mask, 'geohash'].map(train_rt_mode)
    df['roadtype'] = df['roadtype'].fillna(global_rt_mode)

# Create alignment keys
train_keys = train_orig[['geohash', 'timestamp', 'hour', 'day', 'roadtype', 'geo_l4', 'geo_l5', 'demand']].copy()
test_keys = test_orig[['geohash', 'timestamp', 'hour', 'day', 'roadtype', 'geo_l4', 'geo_l5']].copy()

# ============================================================
# 2. Build Day 48 Lookups & LOO Encodings
# ============================================================
print("\n[FEATURES] Computing Spatio-Temporal Target Priors...")

day48 = train_keys[is_day_48].copy()
global_mean = day48['demand'].mean()

def compute_loo_and_lookup(df, group_cols, target='demand'):
    """Computes LOO values for Day48 rows, and standard lookup maps for Day49/Test."""
    group_sum = df.groupby(group_cols)[target].transform('sum')
    group_count = df.groupby(group_cols)[target].transform('count')
    loo_mean = (group_sum - df[target]) / (group_count - 1)
    loo_mean = loo_mean.replace([np.inf, -np.inf], np.nan)
    
    lookup = df.groupby(group_cols)[target].mean()
    return loo_mean.values, lookup

def compute_loo_std_and_lookup(df, group_cols, target='demand'):
    """Computes LOO standard deviation for Day48, standard std lookup for Day49/Test."""
    sum_x = df.groupby(group_cols)[target].transform('sum')
    sum_x2 = df.assign(_tmp_sq=df[target]**2).groupby(group_cols)['_tmp_sq'].transform('sum')
    count = df.groupby(group_cols)[target].transform('count')
    
    loo_sum_x = sum_x - df[target]
    loo_sum_x2 = sum_x2 - df[target]**2
    loo_count = count - 1
    
    loo_var = (loo_sum_x2 - (loo_sum_x**2)/loo_count) / (loo_count - 1)
    loo_var[loo_count <= 1] = np.nan
    loo_var[loo_var < 0] = 0
    loo_std = np.sqrt(loo_var)
    
    lookup = df.groupby(group_cols)[target].std()
    return loo_std.values, lookup

# 1. geo_timestamp_mean
loo_gt_mean, map_gt_mean = compute_loo_and_lookup(day48, ['geohash', 'timestamp'])
# 2. geo_hour_mean
loo_gh_mean, map_gh_mean = compute_loo_and_lookup(day48, ['geohash', 'hour'])
# 3. roadtype_timestamp_mean
loo_rt_mean, map_rt_mean = compute_loo_and_lookup(day48, ['roadtype', 'timestamp'])
# 4. timestamp_mean
loo_ts_mean, map_ts_mean = compute_loo_and_lookup(day48, ['timestamp'])
# 5. geo_timestamp_std
loo_gt_std, map_gt_std = compute_loo_std_and_lookup(day48, ['geohash', 'timestamp'])

# Additional Fallback Maps (Standard means only)
map_l5_ts = day48.groupby(['geo_l5', 'timestamp'])['demand'].mean()
map_l4_ts = day48.groupby(['geo_l4', 'timestamp'])['demand'].mean()

# Track fallback usages
fallback_stats = {'geo_timestamp_mean': 0, 'geo_hour_mean': 0, 'roadtype_timestamp_mean': 0, 'timestamp_mean': 0, 'geo_timestamp_std': 0}

def assign_feature(train_df, test_df, feat_name, loo_vals, main_map, fallback_hierarchy):
    """
    Assigns LOO to Day 48 train, and standard map to Day 49 / Test.
    Applies cascading fallback logic.
    """
    train_out = np.full(len(train_df), np.nan)
    test_out = np.full(len(test_df), np.nan)
    
    # --- TRAIN ASSIGNMENT ---
    # Day 48: Use LOO
    train_out[is_day_48.values] = loo_vals
    # Day 49: Use Map
    d49_keys = train_df[is_day_49].set_index(main_map.index.names).index
    train_out[is_day_49.values] = d49_keys.map(lambda x: main_map.get(x, np.nan)).values
    
    # --- TEST ASSIGNMENT ---
    test_keys_idx = test_df.set_index(main_map.index.names).index
    test_out = test_keys_idx.map(lambda x: main_map.get(x, np.nan)).values.copy()
    
    # --- FALLBACKS ---
    for df, out_arr, prefix in [(train_df, train_out, "Train"), (test_df, test_out, "Test")]:
        initial_nan = np.isnan(out_arr).sum()
        if initial_nan > 0:
            for fb_cols, fb_map in fallback_hierarchy:
                nan_mask = np.isnan(out_arr)
                if nan_mask.sum() == 0: break
                
                if fb_cols == 'global':
                    out_arr[nan_mask] = fb_map
                else:
                    fb_idx = df[nan_mask].set_index(fb_cols).index
                    out_arr[nan_mask] = fb_idx.map(lambda x: fb_map.get(x, np.nan)).values.copy()
                    
            resolved = initial_nan - np.isnan(out_arr).sum()
            fallback_stats[feat_name] += resolved
            
    return train_out, test_out

# Execute Feature 1: geo_timestamp_mean
# Hierarchy: (geohash,timestamp) -> (geo_l5,timestamp) -> (geo_l4,timestamp) -> (roadtype,timestamp) -> (timestamp) -> global_mean
hierarchy_gt = [
    (['geo_l5', 'timestamp'], map_l5_ts),
    (['geo_l4', 'timestamp'], map_l4_ts),
    (['roadtype', 'timestamp'], map_rt_mean),
    (['timestamp'], map_ts_mean),
    ('global', global_mean)
]
train_proc['geo_timestamp_mean'], test_proc['geo_timestamp_mean'] = assign_feature(
    train_keys, test_keys, 'geo_timestamp_mean', loo_gt_mean, map_gt_mean, hierarchy_gt
)

# Execute Feature 2: geo_hour_mean
# Hierarchy: (geohash,hour) -> global_mean
hierarchy_gh = [('global', global_mean)]
train_proc['geo_hour_mean'], test_proc['geo_hour_mean'] = assign_feature(
    train_keys, test_keys, 'geo_hour_mean', loo_gh_mean, map_gh_mean, hierarchy_gh
)

# Execute Feature 3: roadtype_timestamp_mean
# Hierarchy: (roadtype,timestamp) -> (timestamp) -> global_mean
hierarchy_rt = [(['timestamp'], map_ts_mean), ('global', global_mean)]
train_proc['roadtype_timestamp_mean'], test_proc['roadtype_timestamp_mean'] = assign_feature(
    train_keys, test_keys, 'roadtype_timestamp_mean', loo_rt_mean, map_rt_mean, hierarchy_rt
)

# Execute Feature 4: timestamp_mean
# Hierarchy: (timestamp) -> global_mean
hierarchy_ts = [('global', global_mean)]
train_proc['timestamp_mean'], test_proc['timestamp_mean'] = assign_feature(
    train_keys, test_keys, 'timestamp_mean', loo_ts_mean, map_ts_mean, hierarchy_ts
)

# Execute Feature 5: geo_timestamp_std
# Hierarchy: (geohash,timestamp) -> 0.0 (no variance if unseen/single)
hierarchy_std = [('global', 0.0)]
train_proc['geo_timestamp_std'], test_proc['geo_timestamp_std'] = assign_feature(
    train_keys, test_keys, 'geo_timestamp_std', loo_gt_std, map_gt_std, hierarchy_std
)

# Check nulls
print(f"  Nulls in train: {train_proc[['geo_timestamp_mean', 'geo_hour_mean', 'roadtype_timestamp_mean', 'timestamp_mean', 'geo_timestamp_std']].isnull().sum().sum()}")
print(f"  Nulls in test:  {test_proc[['geo_timestamp_mean', 'geo_hour_mean', 'roadtype_timestamp_mean', 'timestamp_mean', 'geo_timestamp_std']].isnull().sum().sum()}")
print(f"  Fallback usages: {fallback_stats}")

# Remove is_day_49 completely
if 'is_day_49' in train_proc.columns: train_proc = train_proc.drop(columns=['is_day_49'])
if 'is_day_49' in test_proc.columns: test_proc = test_proc.drop(columns=['is_day_49'])

# ============================================================
# 3. Retrain Models (XGBoost & CatBoost)
# ============================================================
print("\n[TRAIN] Training Models...")

X_full = train_proc.drop(columns=['demand'])
y_full = train_proc['demand']

X_train = X_full[is_day_48.values]
y_train = y_full[is_day_48.values]
X_val = X_full[is_day_49.values]
y_val = y_full[is_day_49.values]

print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

# --- XGBoost ---
print("\n  >> XGBoost")
xgb_params = {
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 5,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'hist',
    'early_stopping_rounds': 50
}
xgb_model = xgb.XGBRegressor(**xgb_params)
xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
xgb_best_iter = getattr(xgb_model, 'best_iteration', 1000)
xgb_pred = np.clip(xgb_model.predict(X_val), 0, 1)
xgb_r2 = r2_score(y_val, xgb_pred)

# --- CatBoost ---
print("\n  >> CatBoost")
cat_params = {
    'iterations': 1000,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'early_stopping_rounds': 50,
    'verbose': 100
}
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_train, y_train, eval_set=(X_val, y_val))
cat_best_iter = cat_model.get_best_iteration()
cat_pred = np.clip(cat_model.predict(X_val), 0, 1)
cat_r2 = r2_score(y_val, cat_pred)

print("\n" + "-" * 40)
print(f"  XGBoost R2:  {xgb_r2:.6f} (best iter: {xgb_best_iter})")
print(f"  CatBoost R2: {cat_r2:.6f} (best iter: {cat_best_iter})")
print("-" * 40)

print("\n  Feature Importances (Top 20):")
print("  --- XGBoost ---")
xgb_imp = pd.Series(xgb_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(xgb_imp.head(20).items()): print(f"    {i+1:2d}. {feat:30s} {imp:.4f}")

print("\n  --- CatBoost ---")
cat_imp = pd.Series(cat_model.get_feature_importance(), index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(cat_imp.head(20).items()): print(f"    {i+1:2d}. {feat:30s} {imp:.4f}")

# ============================================================
# 4. Optimize Ensemble
# ============================================================
print("\n[ENSEMBLE] Optimizing weights...")
predictions = np.column_stack([xgb_pred, cat_pred])

def objective(weights):
    ensemble_pred = np.dot(predictions, weights)
    return -r2_score(y_val, ensemble_pred)

constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
bounds = [(0, 1), (0, 1)]
result = minimize(objective, [0.5, 0.5], bounds=bounds, constraints=constraints)

opt_weights = result.x
ens_val_pred = np.dot(predictions, opt_weights)
ens_r2 = r2_score(y_val, ens_val_pred)

print(f"  Optimal Weights [XGB, CAT]: {opt_weights.round(4)}")
print(f"  *** Ensemble Validation R2: {ens_r2:.6f} ***")

# ============================================================
# 5. Final Training & Submission
# ============================================================
print("\n[FINAL] Retraining on FULL data...")

xgb_final_params = xgb_params.copy()
xgb_final_params['n_estimators'] = xgb_best_iter
xgb_final_params.pop('early_stopping_rounds', None)
xgb_final = xgb.XGBRegressor(**xgb_final_params)
xgb_final.fit(X_full, y_full, verbose=0)
xgb_test_pred = np.clip(xgb_final.predict(test_proc), 0, 1)

cat_final_params = cat_params.copy()
cat_final_params['iterations'] = cat_best_iter
cat_final_params.pop('early_stopping_rounds', None)
cat_final = CatBoostRegressor(**cat_final_params)
cat_final.fit(X_full, y_full, verbose=0)
cat_test_pred = np.clip(cat_final.predict(test_proc), 0, 1)

final_test_preds = np.clip(opt_weights[0] * xgb_test_pred + opt_weights[1] * cat_test_pred, 0, 1)

submission = pd.DataFrame({
    'Index': test_orig['index'],
    'demand': final_test_preds
})

assert submission.shape == (41778, 2)
submission.to_csv(r'd:\gridathon\submission_spatiotemporal.csv', index=False)

print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  XGBoost R2:  {xgb_r2:.6f}")
print(f"  CatBoost R2: {cat_r2:.6f}")
print(f"  Ensemble R2: {ens_r2:.6f}")
print(f"  Optimal Weights [XGB, CAT]: {opt_weights.round(4)}")
print(f"  Missing Fallbacks Used: {sum(fallback_stats.values())}")
print(f"  Submission Shape: {submission.shape}")
print("=" * 80)
