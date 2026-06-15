import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from scipy.optimize import minimize
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SMOOTHED GEO-HOUR ENSEMBLE PIPELINE")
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

train_orig['hour'] = train_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)
test_orig['hour'] = test_orig['timestamp'].astype(str).str.split(':').str[0].astype(int)

train_orig['geo_l5'] = train_orig['geohash'].str[:5]
test_orig['geo_l5'] = test_orig['geohash'].str[:5]

# Clean up any previously added weak features
weak_feats = ['demand_lag_day48', 'geohash_time_mean_demand', 'geohash_hour_mean', 
              'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean',
              'geo_timestamp_mean', 'geo_timestamp_std', 'roadtype_timestamp_mean', 'timestamp_mean']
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

is_day_48 = train_orig['day'] == 48
is_day_49 = train_orig['day'] == 49

alpha = 20.0
day48_df = train_orig[is_day_48].copy()
global_mean = day48_df['demand'].mean()

groups = {
    'gh': ['geohash', 'hour'],
    'l5': ['geo_l5', 'hour'],
    'rt': ['roadtype', 'hour'],
    'hr': ['hour']
}

stats = {}
for k, gcols in groups.items():
    grp = day48_df.groupby(gcols)['demand']
    sum_y = grp.sum()
    count_y = grp.count()
    smooth_mean = (sum_y + alpha * global_mean) / (count_y + alpha)
    stats[k] = {'sum': sum_y, 'count': count_y, 'smooth': smooth_mean}

def get_mapped_values(df, group_cols, lookup_series):
    temp = df[group_cols].copy()
    temp['__id'] = np.arange(len(temp))
    lookup_df = lookup_series.reset_index(name='__val')
    merged = pd.merge(temp, lookup_df, on=group_cols, how='left')
    merged.sort_values('__id', inplace=True)
    return merged['__val'].values

fallback_usage = {'l5': 0, 'rt': 0, 'hr': 0, 'global': 0}
unseen_gh_hour = 0

def apply_feature(train_full, test_full, k, fallbacks):
    train_out = np.full(len(train_full), np.nan)
    test_out = np.full(len(test_full), np.nan)
    
    gcols = groups[k]
    
    # --- Day 48 LOO ---
    d48 = train_full[is_day_48]
    sum_mapped = get_mapped_values(d48, gcols, stats[k]['sum'])
    count_mapped = get_mapped_values(d48, gcols, stats[k]['count'])
    
    loo_sum = sum_mapped - d48['demand'].values
    loo_count = count_mapped - 1
    loo_smoothed = (loo_sum + alpha * global_mean) / (loo_count + alpha)
    train_out[is_day_48.values] = loo_smoothed
    
    # --- Day 49 & Test Standard ---
    d49 = train_full[is_day_49]
    d49_mapped = get_mapped_values(d49, gcols, stats[k]['smooth'])
    train_out[is_day_49.values] = d49_mapped
    
    test_mapped = get_mapped_values(test_full, gcols, stats[k]['smooth'])
    test_out[:] = test_mapped
    
    # Track unseen geohash-hour combos for diagnostics
    if k == 'gh':
        global unseen_gh_hour
        unseen_gh_hour += np.isnan(d49_mapped).sum() + np.isnan(test_mapped).sum()
    
    # --- Fallbacks ---
    def apply_fallbacks(arr, df, fb_list):
        nan_mask = np.isnan(arr)
        for fb_k in fb_list:
            if not nan_mask.any(): break
            fb_gcols = groups[fb_k]
            fb_mapped = get_mapped_values(df[nan_mask], fb_gcols, stats[fb_k]['smooth'])
            
            resolved = (~np.isnan(fb_mapped)).sum()
            fallback_usage[fb_k] += resolved
            
            arr[nan_mask] = fb_mapped
            nan_mask = np.isnan(arr)
            
        if nan_mask.any():
            fallback_usage['global'] += nan_mask.sum()
            arr[nan_mask] = global_mean
        return arr

    train_out[is_day_49.values] = apply_fallbacks(train_out[is_day_49.values], d49, fallbacks)
    test_out = apply_fallbacks(test_out, test_full, fallbacks)
    
    return train_out, test_out

print("\n[FEATURES] Computing Smoothed Location-Specific Hourly Priors...")

# Feature 1: geo_hour_mean
train_proc['geo_hour_mean'], test_proc['geo_hour_mean'] = apply_feature(
    train_orig, test_orig, 'gh', ['l5', 'rt', 'hr']
)

# Feature 2: geo_l5_hour_mean
train_proc['geo_l5_hour_mean'], test_proc['geo_l5_hour_mean'] = apply_feature(
    train_orig, test_orig, 'l5', ['rt', 'hr']
)

# Feature 3: roadtype_hour_mean
train_proc['roadtype_hour_mean'], test_proc['roadtype_hour_mean'] = apply_feature(
    train_orig, test_orig, 'rt', ['hr']
)

# Feature 4: hour_mean
train_proc['hour_mean'], test_proc['hour_mean'] = apply_feature(
    train_orig, test_orig, 'hr', []
)

# Feature 5 & 6: Counts
def apply_count(train_full, test_full, k):
    train_out = np.full(len(train_full), np.nan)
    test_out = np.full(len(test_full), np.nan)
    gcols = groups[k]
    
    d48 = train_full[is_day_48]
    count_mapped = get_mapped_values(d48, gcols, stats[k]['count'])
    train_out[is_day_48.values] = count_mapped - 1
    
    d49 = train_full[is_day_49]
    train_out[is_day_49.values] = np.nan_to_num(get_mapped_values(d49, gcols, stats[k]['count']), nan=0)
    
    test_out[:] = np.nan_to_num(get_mapped_values(test_full, gcols, stats[k]['count']), nan=0)
    return train_out, test_out

train_proc['geo_hour_count'], test_proc['geo_hour_count'] = apply_count(train_orig, test_orig, 'gh')
train_proc['geo_l5_hour_count'], test_proc['geo_l5_hour_count'] = apply_count(train_orig, test_orig, 'l5')

# Ensure is_day_49 is dropped from final features
if 'is_day_49' in train_proc.columns:
    train_proc = train_proc.drop(columns=['is_day_49'])
if 'is_day_49' in test_proc.columns:
    test_proc = test_proc.drop(columns=['is_day_49'])

print("\n[DIAGNOSTICS]")
print(f"  Unseen geohash-hour combos (Day49+Test): {unseen_gh_hour}")
print(f"  Fallback usage: {fallback_usage}")
print(f"  geo_hour_count mean: {train_proc['geo_hour_count'].mean():.2f}")
print(f"  Correlation geo_hour_mean with target: {train_proc['geo_hour_mean'].corr(train_orig['demand']):.4f}")
print(f"  Correlation geo_hour_count with target: {train_proc['geo_hour_count'].corr(train_orig['demand']):.4f}")

# ============================================================
# 2. Retrain Models
# ============================================================
print("\n[TRAIN] Training Models...")

X_full = train_proc.drop(columns=['demand'])
y_full = train_proc['demand']

X_train = X_full[is_day_48.values]
y_train = y_full[is_day_48.values]
X_val = X_full[is_day_49.values]
y_val = y_full[is_day_49.values]

print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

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

print("\n" + "-" * 40)
print(f"  CatBoost R2: {cat_r2:.6f} (best iter: {cat_best_iter})")
print(f"  XGBoost R2:  {xgb_r2:.6f} (best iter: {xgb_best_iter})")
print("-" * 40)

print("\n[IMPORTANCE] Top 20 Features:")
print("  --- CatBoost ---")
cat_imp = pd.Series(cat_model.get_feature_importance(), index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(cat_imp.head(20).items()): print(f"    {i+1:2d}. {feat:30s} {imp:.4f}")

print("\n  --- XGBoost ---")
xgb_imp = pd.Series(xgb_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(xgb_imp.head(20).items()): print(f"    {i+1:2d}. {feat:30s} {imp:.4f}")

# ============================================================
# 3. Optimize Ensemble Weights
# ============================================================
print("\n[ENSEMBLE] Optimizing weights...")
predictions = np.column_stack([cat_pred, xgb_pred])

def objective(weights):
    ensemble_pred = np.dot(predictions, weights)
    return -r2_score(y_val, ensemble_pred)

constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
bounds = [(0, 1), (0, 1)]
result = minimize(objective, [0.5, 0.5], bounds=bounds, constraints=constraints)

opt_weights = result.x
ens_val_pred = np.dot(predictions, opt_weights)
ens_r2 = r2_score(y_val, ens_val_pred)

print(f"  Optimal Weights [CAT, XGB]: {opt_weights.round(4)}")
print(f"  *** Ensemble Validation R2: {ens_r2:.6f} ***")
print(f"  Comparison vs previous 0.8475 baseline: {ens_r2 - 0.8475:.6f}")

# ============================================================
# 4. Final Training & Submission
# ============================================================
print("\n[FINAL] Retraining on FULL data...")

cat_final_params = cat_params.copy()
cat_final_params['iterations'] = cat_best_iter
cat_final_params.pop('early_stopping_rounds', None)
cat_final = CatBoostRegressor(**cat_final_params)
cat_final.fit(X_full, y_full, verbose=0)
cat_test_pred = np.clip(cat_final.predict(test_proc), 0, 1)

xgb_final_params = xgb_params.copy()
xgb_final_params['n_estimators'] = xgb_best_iter
xgb_final_params.pop('early_stopping_rounds', None)
xgb_final = xgb.XGBRegressor(**xgb_final_params)
xgb_final.fit(X_full, y_full, verbose=0)
xgb_test_pred = np.clip(xgb_final.predict(test_proc), 0, 1)

final_test_preds = np.clip(opt_weights[0] * cat_test_pred + opt_weights[1] * xgb_test_pred, 0, 1)

submission = pd.DataFrame({
    'Index': test_orig['index'],
    'demand': final_test_preds
})

assert submission.shape == (41778, 2)
submission.to_csv(r'd:\gridathon\submission_smoothed_geo_hour.csv', index=False)

print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  CatBoost R2: {cat_r2:.6f}")
print(f"  XGBoost R2:  {xgb_r2:.6f}")
print(f"  Ensemble R2: {ens_r2:.6f}")
print(f"  Optimal Weights [CAT, XGB]: {opt_weights.round(4)}")
print(f"  Fallback Statistics: {fallback_usage}")
print(f"  Submission Shape: {submission.shape}")
print("=" * 80)
