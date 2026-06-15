import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("LAG FEATURES (LEAK-FREE) + RETRAIN PIPELINE")
print("=" * 80)

# ============================================================
# Load all data
# ============================================================
print("\n[LOAD] Loading data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

train_orig.columns = train_orig.columns.str.strip().str.lower().str.replace(' ', '_')
test_orig.columns = test_orig.columns.str.strip().str.lower().str.replace(' ', '_')

# Remove old lag features if they exist from previous run
for col in ['demand_lag_day48', 'geohash_time_mean_demand']:
    if col in train_proc.columns:
        train_proc = train_proc.drop(columns=[col])
    if col in test_proc.columns:
        test_proc = test_proc.drop(columns=[col])

print(f"  train_orig: {train_orig.shape}, test_orig: {test_orig.shape}")
print(f"  train_proc: {train_proc.shape}, test_proc: {test_proc.shape}")

train_keys = train_orig[['geohash', 'timestamp', 'day', 'demand']].copy()
test_keys = test_orig[['geohash', 'timestamp', 'day']].copy()

# ============================================================
# Build Day 48 lookup tables (standard means)
# ============================================================
print("\n[LOOKUP] Building Day 48 lookup tables...")
day48 = train_orig[train_orig['day'] == 48].copy()

# Standard geo x timestamp mean
geo_ts_mean = day48.groupby(['geohash', 'timestamp'])['demand'].mean()
print(f"  geo x ts mean lookup size: {len(geo_ts_mean)}")

# Geohash-only mean
geo_mean = day48.groupby('geohash')['demand'].mean()
print(f"  geohash mean lookup size: {len(geo_mean)}")

# Timestamp-only mean
ts_mean = day48.groupby('timestamp')['demand'].mean()
print(f"  timestamp mean lookup size: {len(ts_mean)}")

# Global Day 48 mean
global_d48_mean = day48['demand'].mean()
print(f"  Global Day 48 mean: {global_d48_mean:.6f}")

# ============================================================
# For Day 48 train rows: use LEAVE-ONE-OUT mean to avoid leakage
# For Day 49 train rows + test: use standard Day 48 means
# ============================================================
print("\n[FEAT] Computing leak-free lag features...")

# --- Day 48 train rows: leave-one-out for geo x ts ---
# group sum and count
day48_geo_ts_sum = day48.groupby(['geohash', 'timestamp'])['demand'].transform('sum')
day48_geo_ts_count = day48.groupby(['geohash', 'timestamp'])['demand'].transform('count')
# LOO mean = (group_sum - own_demand) / (group_count - 1)
day48_loo_geo_ts = (day48_geo_ts_sum - day48['demand']) / (day48_geo_ts_count - 1)
# When count == 1, LOO is NaN; fallback to geohash mean
day48_loo_geo_ts_vals = day48_loo_geo_ts.values

# Day 48: leave-one-out for geohash-only
day48_geo_sum = day48.groupby('geohash')['demand'].transform('sum')
day48_geo_count = day48.groupby('geohash')['demand'].transform('count')
day48_loo_geo = (day48_geo_sum - day48['demand']) / (day48_geo_count - 1)
day48_loo_geo_vals = day48_loo_geo.values

# --- Build train lag features ---
train_lag1 = np.full(len(train_orig), np.nan)
train_lag2 = np.full(len(train_orig), np.nan)

# Day 48 rows
d48_mask = train_orig['day'] == 48
d49_mask = train_orig['day'] == 49

# Feature 1: demand_lag_day48
# Day 48: LOO geo x ts mean
train_lag1[d48_mask.values] = day48_loo_geo_ts_vals
# Fallback for count=1 cases: LOO geohash mean
nan_mask = np.isnan(train_lag1) & d48_mask.values
if nan_mask.sum() > 0:
    train_lag1[nan_mask] = day48_loo_geo_vals[np.isnan(day48_loo_geo_ts_vals)]
# Still NaN? global mean
train_lag1[np.isnan(train_lag1) & d48_mask.values] = global_d48_mean

# Day 49: standard geo x ts lookup
d49_rows = train_orig[d49_mask]
d49_lag = d49_rows.set_index(['geohash', 'timestamp']).index.map(
    lambda x: geo_ts_mean.get(x, np.nan)
)
train_lag1[d49_mask.values] = d49_lag.values
# Fallback: geohash mean
nan_d49 = np.isnan(train_lag1) & d49_mask.values
if nan_d49.sum() > 0:
    train_lag1[nan_d49] = train_orig.loc[nan_d49, 'geohash'].map(geo_mean).values
# Still NaN? global mean
train_lag1[np.isnan(train_lag1)] = global_d48_mean

# Feature 2: geohash_time_mean_demand (same values, different fallback chain)
# Day 48: LOO geo x ts mean
train_lag2[d48_mask.values] = day48_loo_geo_ts_vals
# Fallback: LOO geohash mean
nan_mask2 = np.isnan(train_lag2) & d48_mask.values
if nan_mask2.sum() > 0:
    train_lag2[nan_mask2] = day48_loo_geo_vals[np.isnan(day48_loo_geo_ts_vals)]
# Fallback: timestamp mean
still_nan = np.isnan(train_lag2) & d48_mask.values
if still_nan.sum() > 0:
    train_lag2[still_nan] = train_orig.loc[still_nan, 'timestamp'].map(ts_mean).values
train_lag2[np.isnan(train_lag2) & d48_mask.values] = global_d48_mean

# Day 49: standard lookup
train_lag2[d49_mask.values] = d49_lag.values
nan_d49_2 = np.isnan(train_lag2) & d49_mask.values
if nan_d49_2.sum() > 0:
    train_lag2[nan_d49_2] = train_orig.loc[nan_d49_2, 'geohash'].map(geo_mean).values
nan_d49_3 = np.isnan(train_lag2) & d49_mask.values
if nan_d49_3.sum() > 0:
    train_lag2[nan_d49_3] = train_orig.loc[nan_d49_3, 'timestamp'].map(ts_mean).values
train_lag2[np.isnan(train_lag2)] = global_d48_mean

train_proc['demand_lag_day48'] = train_lag1
train_proc['geohash_time_mean_demand'] = train_lag2

print(f"  Train demand_lag_day48 nulls: {np.isnan(train_lag1).sum()}")
print(f"  Train geohash_time_mean_demand nulls: {np.isnan(train_lag2).sum()}")

# --- Build test lag features ---
print("\n  Building test lag features (standard Day 48 lookup)...")

test_lag1 = np.full(len(test_orig), np.nan)
test_lag2 = np.full(len(test_orig), np.nan)

# Standard geo x ts lookup for test
test_idx = test_orig.set_index(['geohash', 'timestamp']).index
test_lag1_vals = test_idx.map(lambda x: geo_ts_mean.get(x, np.nan))
test_lag1[:] = test_lag1_vals.values

direct = (~np.isnan(test_lag1)).sum()
# Fallback: geohash mean
nan_test = np.isnan(test_lag1)
if nan_test.sum() > 0:
    test_lag1[nan_test] = test_orig.loc[nan_test, 'geohash'].map(geo_mean).values
geo_fb = nan_test.sum() - np.isnan(test_lag1).sum()
test_lag1[np.isnan(test_lag1)] = global_d48_mean
print(f"  Test demand_lag_day48: direct={direct}, geo fallback={geo_fb}, global fallback={len(test_orig)-direct-geo_fb}")

# Feature 2 for test: same but with ts fallback
test_lag2[:] = test_lag1_vals.values
nan_test2 = np.isnan(test_lag2)
if nan_test2.sum() > 0:
    test_lag2[nan_test2] = test_orig.loc[nan_test2, 'geohash'].map(geo_mean).values
nan_test3 = np.isnan(test_lag2)
if nan_test3.sum() > 0:
    test_lag2[nan_test3] = test_orig.loc[nan_test3, 'timestamp'].map(ts_mean).values
test_lag2[np.isnan(test_lag2)] = global_d48_mean

test_proc['demand_lag_day48'] = test_lag1
test_proc['geohash_time_mean_demand'] = test_lag2

print(f"  Test demand_lag_day48 nulls: {np.isnan(test_lag1).sum()}")
print(f"  Test geohash_time_mean_demand nulls: {np.isnan(test_lag2).sum()}")

# ============================================================
# Validate
# ============================================================
print("\n[VALIDATE]")
demand = train_proc['demand']
print(f"  Correlation with demand:")
print(f"    demand_lag_day48:          {train_proc['demand_lag_day48'].corr(demand):.6f}")
print(f"    geohash_time_mean_demand:  {train_proc['geohash_time_mean_demand'].corr(demand):.6f}")
print(f"  Updated shapes: train={train_proc.shape}, test={test_proc.shape}")
print(f"  Nulls: train={train_proc.isnull().sum().sum()}, test={test_proc.isnull().sum().sum()}")

# Save
train_proc.to_csv(r'd:\gridathon\dataset\train_processed.csv', index=False)
test_proc.to_csv(r'd:\gridathon\dataset\test_processed.csv', index=False)
print("  Saved updated CSVs")

# ============================================================
# Retrain XGBoost
# ============================================================
print("\n" + "=" * 80)
print("RETRAINING XGBOOST")
print("=" * 80)

X_full = train_proc.drop(columns=['demand'])
y_full = train_proc['demand']

train_mask = X_full['is_day_49'] == 0
val_mask = X_full['is_day_49'] == 1

X_train = X_full[train_mask]
y_train = y_full[train_mask]
X_val = X_full[val_mask]
y_val = y_full[val_mask]

print(f"\n  X_train: {X_train.shape}, X_val: {X_val.shape}")

params = {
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
    'early_stopping_rounds': 50,
}

model = xgb.XGBRegressor(**params)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)

try:
    best_iter = model.best_iteration
except AttributeError:
    best_iter = 1000
print(f"\n  Best iteration: {best_iter}")

y_val_pred = model.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_rmse = np.sqrt(np.mean((y_val - y_val_pred) ** 2))

print(f"\n  *** Validation R2 score: {val_r2:.6f} ***")
print(f"  Validation RMSE:         {val_rmse:.6f}")

print(f"\n  Top 15 Feature Importances:")
feat_imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(feat_imp.head(15).items()):
    print(f"    {i+1:3d}. {feat:35s} {imp:.4f}")

top_feat = feat_imp.index[0]
print(f"\n  Is demand_lag_day48 the top feature? {'YES' if top_feat == 'demand_lag_day48' else f'NO - top is {top_feat}'}")

# ============================================================
# Final submission
# ============================================================
print("\n[FINAL] Retraining on ALL data...")

X_full_final = X_full.drop(columns=['is_day_49'])
test_final = test_proc.drop(columns=['is_day_49'])

final_params = params.copy()
final_params['n_estimators'] = best_iter
final_params.pop('early_stopping_rounds', None)

final_model = xgb.XGBRegressor(**final_params)
final_model.fit(X_full_final, y_full, verbose=50)

test_preds = np.clip(final_model.predict(test_final), 0, 1)
print(f"  Predictions: min={test_preds.min():.6f}, max={test_preds.max():.6f}, mean={test_preds.mean():.6f}")

submission = pd.DataFrame({'Index': test_orig['index'], 'demand': test_preds})
assert submission.shape == (41778, 2)
submission.to_csv(r'd:\gridathon\submission.csv', index=False)

print(f"  Submission shape: {submission.shape} OK")
print(submission.head(10).to_string())

print("\n" + "=" * 80)
print("DONE!")
print("=" * 80)
