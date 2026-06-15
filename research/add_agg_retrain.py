import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("AGGREGATION FEATURES + RETRAIN PIPELINE")
print("=" * 80)

# ============================================================
# Load data
# ============================================================
print("\n[LOAD] Loading data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

train_orig.columns = train_orig.columns.str.strip().str.lower().str.replace(' ', '_')
test_orig.columns = test_orig.columns.str.strip().str.lower().str.replace(' ', '_')

# Parse hour from original timestamp
train_orig['hour'] = train_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)
test_orig['hour'] = test_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)

# Drop old weak features
for col in ['demand_lag_day48', 'geohash_time_mean_demand']:
    if col in train_proc.columns:
        train_proc = train_proc.drop(columns=[col])
    if col in test_proc.columns:
        test_proc = test_proc.drop(columns=[col])

print(f"  train_orig: {train_orig.shape}, test_orig: {test_orig.shape}")
print(f"  train_proc: {train_proc.shape}, test_proc: {test_proc.shape}")

# Keep join keys aligned by row order
train_keys = train_orig[['geohash', 'hour', 'day', 'roadtype', 'numberoflanes']].copy()
test_keys = test_orig[['geohash', 'hour', 'day', 'roadtype', 'numberoflanes']].copy()

# Impute roadtype in keys (same logic as feature_engineering.py — mode per geohash)
train_rt_mode = train_orig[train_orig['roadtype'].notna()].groupby('geohash')['roadtype'].agg(
    lambda x: x.mode().iloc[0])
global_rt_mode = train_orig['roadtype'].mode().iloc[0]
for keys_df in [train_keys, test_keys]:
    mask = keys_df['roadtype'].isnull()
    keys_df.loc[mask, 'roadtype'] = keys_df.loc[mask, 'geohash'].map(train_rt_mode)
    keys_df['roadtype'] = keys_df['roadtype'].fillna(global_rt_mode)

# ============================================================
# Build Day 48 aggregations
# ============================================================
print("\n[AGG] Building Day 48 aggregation lookups...")
day48 = train_orig[train_orig['day'] == 48].copy()
# Impute roadtype in day48 too
mask48 = day48['roadtype'].isnull()
day48.loc[mask48, 'roadtype'] = day48.loc[mask48, 'geohash'].map(train_rt_mode)
day48['roadtype'] = day48['roadtype'].fillna(global_rt_mode)

global_d48_mean = day48['demand'].mean()
print(f"  Global Day 48 mean: {global_d48_mean:.6f}")

# 1. geohash_hour_mean
gh_hour_mean = day48.groupby(['geohash', 'hour'])['demand'].mean()
print(f"  geohash x hour groups: {len(gh_hour_mean)}")

# 2. geohash_mean_demand
gh_mean = day48.groupby('geohash')['demand'].mean()
print(f"  geohash groups: {len(gh_mean)}")

# 3. roadtype_hour_mean
rt_hour_mean = day48.groupby(['roadtype', 'hour'])['demand'].mean()
print(f"  roadtype x hour groups: {len(rt_hour_mean)}")

# 4. geohash_numberoflanes_mean
gh_lanes_mean = day48.groupby(['geohash', 'numberoflanes'])['demand'].mean()
print(f"  geohash x lanes groups: {len(gh_lanes_mean)}")

# Also useful: roadtype mean as fallback
rt_mean = day48.groupby('roadtype')['demand'].mean()

# ============================================================
# Merge features into train_proc and test_proc
# ============================================================
print("\n[MERGE] Adding aggregation features...")

def merge_feature(keys_df, proc_df, lookup, key_cols, feat_name, fallbacks, label):
    """Merge a lookup into proc_df using keys_df for join columns."""
    # Build multi-index lookup
    vals = np.full(len(keys_df), np.nan)
    
    if len(key_cols) == 2:
        idx = list(zip(keys_df[key_cols[0]], keys_df[key_cols[1]]))
        for i, k in enumerate(idx):
            if k in lookup.index:
                vals[i] = lookup[k]
    elif len(key_cols) == 1:
        vals = keys_df[key_cols[0]].map(lookup).values
    
    direct = (~np.isnan(vals)).sum()
    
    # Apply fallbacks in order
    for fb_name, fb_lookup, fb_key in fallbacks:
        mask = np.isnan(vals)
        if mask.sum() == 0:
            break
        if fb_lookup is None:  # scalar fallback
            vals[mask] = fb_key
        else:
            fb_vals = keys_df.loc[mask, fb_key].map(fb_lookup).values
            vals[mask] = fb_vals
    
    # Final global fallback
    vals[np.isnan(vals)] = global_d48_mean
    
    remaining_nan = np.isnan(vals).sum()
    print(f"  {label} {feat_name}: direct={direct}/{len(keys_df)}, nulls_remaining={remaining_nan}")
    
    proc_df[feat_name] = vals
    return proc_df

# --- Feature 1: geohash_hour_mean ---
for keys_df, proc_df, label in [(train_keys, train_proc, "Train"), (test_keys, test_proc, "Test")]:
    vals = np.full(len(keys_df), np.nan)
    idx = list(zip(keys_df['geohash'], keys_df['hour']))
    for i, k in enumerate(idx):
        if k in gh_hour_mean.index:
            vals[i] = gh_hour_mean[k]
    direct = (~np.isnan(vals)).sum()
    # Fallback: geohash mean
    mask = np.isnan(vals)
    vals[mask] = keys_df.loc[mask, 'geohash'].map(gh_mean).values
    # Fallback: global
    vals[np.isnan(vals)] = global_d48_mean
    print(f"  {label} geohash_hour_mean: direct={direct}/{len(keys_df)}, final_nulls={np.isnan(vals).sum()}")
    proc_df['geohash_hour_mean'] = vals

# --- Feature 2: geohash_mean_demand ---
for keys_df, proc_df, label in [(train_keys, train_proc, "Train"), (test_keys, test_proc, "Test")]:
    vals = keys_df['geohash'].map(gh_mean).values.copy()
    direct = (~np.isnan(vals)).sum()
    vals[np.isnan(vals)] = global_d48_mean
    print(f"  {label} geohash_mean_demand: direct={direct}/{len(keys_df)}, final_nulls={np.isnan(vals).sum()}")
    proc_df['geohash_mean_demand'] = vals

# --- Feature 3: roadtype_hour_mean ---
for keys_df, proc_df, label in [(train_keys, train_proc, "Train"), (test_keys, test_proc, "Test")]:
    vals = np.full(len(keys_df), np.nan)
    idx = list(zip(keys_df['roadtype'], keys_df['hour']))
    for i, k in enumerate(idx):
        if k in rt_hour_mean.index:
            vals[i] = rt_hour_mean[k]
    direct = (~np.isnan(vals)).sum()
    # Fallback: roadtype mean
    mask = np.isnan(vals)
    vals[mask] = keys_df.loc[mask, 'roadtype'].map(rt_mean).values
    vals[np.isnan(vals)] = global_d48_mean
    print(f"  {label} roadtype_hour_mean: direct={direct}/{len(keys_df)}, final_nulls={np.isnan(vals).sum()}")
    proc_df['roadtype_hour_mean'] = vals

# --- Feature 4: geohash_numberoflanes_mean ---
for keys_df, proc_df, label in [(train_keys, train_proc, "Train"), (test_keys, test_proc, "Test")]:
    vals = np.full(len(keys_df), np.nan)
    idx = list(zip(keys_df['geohash'], keys_df['numberoflanes']))
    for i, k in enumerate(idx):
        if k in gh_lanes_mean.index:
            vals[i] = gh_lanes_mean[k]
    direct = (~np.isnan(vals)).sum()
    mask = np.isnan(vals)
    vals[mask] = keys_df.loc[mask, 'geohash'].map(gh_mean).values
    vals[np.isnan(vals)] = global_d48_mean
    print(f"  {label} geohash_lanes_mean: direct={direct}/{len(keys_df)}, final_nulls={np.isnan(vals).sum()}")
    proc_df['geohash_numberoflanes_mean'] = vals

# ============================================================
# Validate
# ============================================================
print("\n[VALIDATE]")
demand = train_proc['demand']
new_feats = ['geohash_hour_mean', 'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean']
print("  Correlations with demand:")
for f in new_feats:
    print(f"    {f:35s} {train_proc[f].corr(demand):.6f}")

print(f"\n  Shapes: train={train_proc.shape}, test={test_proc.shape}")
print(f"  Nulls: train={train_proc.isnull().sum().sum()}, test={test_proc.isnull().sum().sum()}")

print(f"\n  All features ({len(train_proc.columns) - 1}):")
for i, c in enumerate([c for c in train_proc.columns if c != 'demand']):
    print(f"    {i+1:3d}. {c}")

# Save
train_proc.to_csv(r'd:\gridathon\dataset\train_processed.csv', index=False)
test_proc.to_csv(r'd:\gridathon\dataset\test_processed.csv', index=False)
print("\n  Saved updated CSVs")

# ============================================================
# Retrain XGBoost
# ============================================================
print("\n" + "=" * 80)
print("RETRAINING XGBOOST")
print("=" * 80)

X_full = train_proc.drop(columns=['demand'])
y_full = train_proc['demand']

X_train = X_full[X_full['is_day_49'] == 0]
y_train = y_full[X_full['is_day_49'] == 0]
X_val = X_full[X_full['is_day_49'] == 1]
y_val = y_full[X_full['is_day_49'] == 1]

print(f"\n  X_train: {X_train.shape}, X_val: {X_val.shape}")

params = {
    'n_estimators': 2000,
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
    best_iter = params['n_estimators']
print(f"\n  Best iteration: {best_iter}")

y_val_pred = model.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_rmse = np.sqrt(np.mean((y_val - y_val_pred) ** 2))
val_mae = np.mean(np.abs(y_val - y_val_pred))

print(f"\n  *** Validation R2 score: {val_r2:.6f} ***")
print(f"  Validation RMSE:         {val_rmse:.6f}")
print(f"  Validation MAE:          {val_mae:.6f}")

print(f"\n  Top 15 Feature Importances:")
feat_imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(feat_imp.head(15).items()):
    print(f"    {i+1:3d}. {feat:35s} {imp:.4f}")

top3 = list(feat_imp.head(3).index)
print(f"\n  Top 3: {top3}")
if 'geohash_hour_mean' in top3 or 'roadtype_hour_mean' in top3:
    print("  YES - aggregation feature in top 3!")
else:
    print("  NO - roadtype dummies still dominate")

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
print(f"\n  Predictions: min={test_preds.min():.6f}, max={test_preds.max():.6f}, mean={test_preds.mean():.6f}")

submission = pd.DataFrame({'Index': test_orig['index'], 'demand': test_preds})
assert submission.shape == (41778, 2)
submission.to_csv(r'd:\gridathon\submission.csv', index=False)
print(f"  Submission: {submission.shape} OK")
print(submission.head(10).to_string())

print("\n" + "=" * 80)
print("DONE!")
print("=" * 80)
