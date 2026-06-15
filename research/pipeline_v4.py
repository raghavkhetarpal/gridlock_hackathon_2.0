import pandas as pd
import numpy as np
import geohash2
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
import optuna
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 80)
print("PIPELINE V4 — BALANCED CAPACITY + NEW FEATURES + ISOTONIC")
print("=" * 80)

# =============================================================================
# STEP 1 — FEATURE ENGINEERING
# =============================================================================
print("\n[STEP 1] Feature Engineering...")

train_raw = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test_raw = pd.read_csv(r'd:\gridathon\dataset\test.csv')
train_raw.columns = train_raw.columns.str.strip().str.lower().str.replace(' ', '_')
test_raw.columns = test_raw.columns.str.strip().str.lower().str.replace(' ', '_')

# Geohash decode
all_gh = pd.concat([train_raw['geohash'], test_raw['geohash']]).unique()
gh_map = {}
for gh in all_gh:
    try:
        lat, lon = geohash2.decode(gh)
        gh_map[gh] = (float(lat), float(lon))
    except:
        gh_map[gh] = (np.nan, np.nan)
gh_df = pd.DataFrame.from_dict(gh_map, orient='index', columns=['latitude', 'longitude'])
for df in [train_raw, test_raw]:
    df['latitude'] = df['geohash'].map(gh_df['latitude'])
    df['longitude'] = df['geohash'].map(gh_df['longitude'])

# Timestamp features
for df in [train_raw, test_raw]:
    parts = df['timestamp'].astype(str).str.split(':')
    df['hour'] = parts.str[0].astype(int)
    df['minute'] = parts.str[1].astype(int)
    mins = df['hour'] * 60 + df['minute']
    df['time_sin'] = np.sin(2 * np.pi * mins / 1440)
    df['time_cos'] = np.cos(2 * np.pi * mins / 1440)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['is_peak_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)

# Geohash prefixes
for df in [train_raw, test_raw]:
    df['geo_l3'] = df['geohash'].str[:3]
    df['geo_l4'] = df['geohash'].str[:4]
    df['geo_l5'] = df['geohash'].str[:5]

# Missingness flags
for df in [train_raw, test_raw]:
    df['temp_missing'] = df['temperature'].isnull().astype(int)
    df['weather_missing'] = df['weather'].isnull().astype(int)
    df['roadtype_missing'] = df['roadtype'].isnull().astype(int)

# Impute temperature
temp_med_geo = train_raw.groupby('geohash')['temperature'].median()
global_temp_med = train_raw['temperature'].median()
for df in [train_raw, test_raw]:
    mask = df['temperature'].isnull()
    df.loc[mask, 'temperature'] = df.loc[mask, 'geohash'].map(temp_med_geo)
    df['temperature'] = df['temperature'].fillna(global_temp_med)

# Impute weather
wm = train_raw[train_raw['weather'].notna()].groupby('geohash')['weather'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
gw = train_raw['weather'].mode().iloc[0]
for df in [train_raw, test_raw]:
    mask = df['weather'].isnull()
    df.loc[mask, 'weather'] = df.loc[mask, 'geohash'].map(wm)
    df['weather'] = df['weather'].fillna(gw)

# Impute roadtype
rm_map = train_raw[train_raw['roadtype'].notna()].groupby('geohash')['roadtype'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
gr = train_raw['roadtype'].mode().iloc[0]
for df in [train_raw, test_raw]:
    mask = df['roadtype'].isnull()
    df.loc[mask, 'roadtype'] = df.loc[mask, 'geohash'].map(rm_map)
    df['roadtype'] = df['roadtype'].fillna(gr)

# One-hot encode roadtype and weather
for prefix, col in [('roadtype', 'roadtype'), ('weather', 'weather')]:
    tr_dum = pd.get_dummies(train_raw[col], prefix=prefix).astype(int)
    te_dum = pd.get_dummies(test_raw[col], prefix=prefix).astype(int)
    for c in tr_dum.columns:
        if c not in te_dum.columns:
            te_dum[c] = 0
    te_dum = te_dum[tr_dum.columns]
    train_raw = pd.concat([train_raw, tr_dum], axis=1)
    test_raw = pd.concat([test_raw, te_dum], axis=1)

# Binary encode
for df in [train_raw, test_raw]:
    df['largevehicles_allowed'] = (df['largevehicles'] == 'Allowed').astype(int)
    df['landmarks_yes'] = (df['landmarks'] == 'Yes').astype(int)
    df['numberoflanes'] = df['numberoflanes'].fillna(df['numberoflanes'].median())

# CHANGE 4a — lanes_x_largevehicles
for df in [train_raw, test_raw]:
    df['lanes_x_largevehicles'] = df['numberoflanes'] * df['largevehicles_allowed']

# OOF target encoding for geohash (5-fold KFold on train only)
print("  OOF target encoding geohash...")
train_raw['geohash_te'] = np.nan
kf = KFold(n_splits=5, shuffle=True, random_state=42)
global_mean = train_raw['demand'].mean()
for tr_idx, val_idx in kf.split(train_raw):
    fold_means = train_raw.iloc[tr_idx].groupby('geohash')['demand'].mean()
    train_raw.iloc[val_idx, train_raw.columns.get_loc('geohash_te')] = (
        train_raw.iloc[val_idx]['geohash'].map(fold_means).fillna(global_mean).values)
train_raw['geohash_te'] = train_raw['geohash_te'].fillna(global_mean)
geo_te_map = train_raw.groupby('geohash')['demand'].mean()
test_raw['geohash_te'] = test_raw['geohash'].map(geo_te_map).fillna(global_mean)

# Geo prefix target encoding
for col in ['geo_l3', 'geo_l4', 'geo_l5']:
    te_map = train_raw.groupby(col)['demand'].mean()
    te_name = f'{col}_te'
    train_raw[te_name] = train_raw[col].map(te_map).fillna(global_mean)
    test_raw[te_name] = test_raw[col].map(te_map).fillna(global_mean)

# CHANGE 4b — geohash_hour_mean (OOF on train only)
print("  OOF geohash_hour_mean...")
train_raw['_gh_hour'] = train_raw['geohash'] + '_' + train_raw['hour'].astype(str)
test_raw['_gh_hour'] = test_raw['geohash'] + '_' + test_raw['hour'].astype(str)
train_raw['geohash_hour_mean'] = np.nan
for tr_idx, val_idx in kf.split(train_raw):
    fold_means = train_raw.iloc[tr_idx].groupby('_gh_hour')['demand'].mean()
    train_raw.iloc[val_idx, train_raw.columns.get_loc('geohash_hour_mean')] = (
        train_raw.iloc[val_idx]['_gh_hour'].map(fold_means).fillna(global_mean).values)
train_raw['geohash_hour_mean'] = train_raw['geohash_hour_mean'].fillna(global_mean)
gh_hour_map = train_raw.groupby('_gh_hour')['demand'].mean()
test_raw['geohash_hour_mean'] = test_raw['_gh_hour'].map(gh_hour_map).fillna(global_mean)

# CHANGE 4c — hour_roadtype_mean (computed on train only)
print("  hour_roadtype_mean...")
train_raw['_hour_rt'] = train_raw['hour'].astype(str) + '_' + train_raw['roadtype']
test_raw['_hour_rt'] = test_raw['hour'].astype(str) + '_' + test_raw['roadtype']
hour_rt_map = train_raw.groupby('_hour_rt')['demand'].mean()
train_raw['hour_roadtype_mean'] = train_raw['_hour_rt'].map(hour_rt_map).fillna(global_mean)
test_raw['hour_roadtype_mean'] = test_raw['_hour_rt'].map(hour_rt_map).fillna(global_mean)

# Save day/hour before dropping
train_day = train_raw['day'].values.copy()
train_hour_vals = train_raw['hour'].values.copy()

# Drop original string/helper columns
drop_cols = ['index', 'geohash', 'timestamp', 'day', 'roadtype', 'weather',
             'largevehicles', 'landmarks', 'geo_l3', 'geo_l4', 'geo_l5',
             '_gh_hour', '_hour_rt']
demand = train_raw['demand'].copy()
train_proc = train_raw.drop(columns=[c for c in drop_cols + ['demand'] if c in train_raw.columns])
test_proc = test_raw.drop(columns=[c for c in drop_cols if c in test_raw.columns])
train_proc['demand'] = demand.values
train_proc['day'] = train_day

# Regime from dummies
train_proc['_regime'] = 'Residential'
train_proc.loc[train_proc['roadtype_Highway'] == 1, '_regime'] = 'Highway'
train_proc.loc[train_proc['roadtype_Street'] == 1, '_regime'] = 'Street'
test_proc['_regime'] = 'Residential'
test_proc.loc[test_proc['roadtype_Highway'] == 1, '_regime'] = 'Highway'
test_proc.loc[test_proc['roadtype_Street'] == 1, '_regime'] = 'Street'

print(f"  Train: {train_proc.shape}, Test: {test_proc.shape}")

# =============================================================================
# STEP 2 — VALIDATION SPLIT
# =============================================================================
print("\n[STEP 2] Validation split...")
is_day49 = train_proc['day'] == 49
is_day48_late = (train_proc['day'] == 48) & (train_proc['hour'] >= 16)
val_mask = is_day49 | is_day48_late
train_mask = ~val_mask
print(f"  Train: {train_mask.sum()}, Val: {val_mask.sum()}")

# =============================================================================
# STEP 3 — REGIME SPLITTING
# =============================================================================
print("\n[STEP 3] Regime splitting...")
feature_cols = [c for c in train_proc.columns if c not in ['demand', 'day', '_regime']]

regimes = {}
for regime in ['Highway', 'Residential', 'Street']:
    r_all = train_proc['_regime'] == regime
    r_tr = train_mask & r_all
    r_va = val_mask & r_all
    regimes[regime] = {
        'X_train': train_proc.loc[r_tr, feature_cols],
        'y_train': train_proc.loc[r_tr, 'demand'],
        'X_val': train_proc.loc[r_va, feature_cols],
        'y_val': train_proc.loc[r_va, 'demand'],
        'train_idx': r_tr, 'val_idx': r_va,
    }
    print(f"  {regime}: train={r_tr.sum()}, val={r_va.sum()}")

# =============================================================================
# STEP 4 — OPTUNA (80 trials, balanced search space)
# =============================================================================
print("\n[STEP 4] Optuna tuning (80 trials per regime)...")

def hw_transform(y): return np.log1p(y * 5)
def hw_inv(z): return np.expm1(z) / 5

best_params = {}
for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')
    if use_log:
        z_tr, z_va = hw_transform(y_tr), hw_transform(y_va)

    def objective(trial):
        p = {
            'depth': trial.suggest_int('depth', 3, 6),
            'iterations': trial.suggest_int('iterations', 300, 3000, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.12, log=True),
            'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 3, 20),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 2.0),
            'random_strength': trial.suggest_float('random_strength', 0.0, 2.0),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 40),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.6, 1.0),
            'random_seed': 52, 'early_stopping_rounds': 100, 'verbose': False,
        }
        m = CatBoostRegressor(**p)
        if use_log:
            m.fit(X_tr, z_tr, eval_set=(X_va, z_va))
            pred = np.clip(hw_inv(m.predict(X_va)), 0, 1)
        else:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            pred = np.clip(m.predict(X_va), 0, 1)
        trial.set_user_attr('best_iter', m.get_best_iteration())
        return r2_score(y_va, pred)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=80, show_progress_bar=True)
    bp = study.best_params
    bp['best_iteration'] = study.best_trial.user_attrs['best_iter']
    best_params[regime] = bp
    print(f"  {regime}: R²={study.best_value:.6f}, depth={bp['depth']}, iter={bp['iterations']}(early={bp['best_iteration']}), lr={bp['learning_rate']:.6f}")

# =============================================================================
# STEP 5 — ISOTONIC CALIBRATION (fit on validation only)
# =============================================================================
print("\n[STEP 5] Isotonic calibration...")
iso_models = {}
regime_val_r2 = {}

for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    bp = best_params[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')
    p = {k: v for k, v in bp.items() if k != 'best_iteration'}
    p['random_seed'] = 52; p['early_stopping_rounds'] = 100; p['verbose'] = False
    m = CatBoostRegressor(**p)
    if use_log:
        m.fit(X_tr, hw_transform(y_tr), eval_set=(X_va, hw_transform(y_va)))
        raw = np.clip(hw_inv(m.predict(X_va)), 0, 1)
    else:
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        raw = np.clip(m.predict(X_va), 0, 1)
    r2_pre = r2_score(y_va, raw)
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    iso.fit(raw, y_va)
    cal = iso.predict(raw)
    r2_post = r2_score(y_va, cal)
    iso_models[regime] = iso
    regime_val_r2[regime] = r2_post
    print(f"  {regime}: pre-iso R²={r2_pre:.6f}, post-iso R²={r2_post:.6f}")

# =============================================================================
# STEP 6 — SEED SELECTION (best single seed by raw R² before isotonic)
# =============================================================================
print("\n[STEP 6] Seed selection...")
seeds_to_test = [42, 52, 72, 102, 123, 200]
best_seeds = {}

for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    bp = best_params[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')
    best_r2, best_s = -999, 52
    for s in seeds_to_test:
        p = {k: v for k, v in bp.items() if k != 'best_iteration'}
        p['random_seed'] = s; p['early_stopping_rounds'] = 100; p['verbose'] = False
        m = CatBoostRegressor(**p)
        if use_log:
            m.fit(X_tr, hw_transform(y_tr), eval_set=(X_va, hw_transform(y_va)))
            raw = np.clip(hw_inv(m.predict(X_va)), 0, 1)
        else:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            raw = np.clip(m.predict(X_va), 0, 1)
        r2 = r2_score(y_va, raw)
        print(f"    {regime} seed={s}: raw R²={r2:.6f}")
        if r2 > best_r2:
            best_r2, best_s = r2, s
    best_seeds[regime] = best_s
    print(f"  {regime} best seed: {best_s} (raw R²={best_r2:.6f})")

# Recompute val R² with best seed + isotonic
print("\n  Recomputing val R² with best seeds + isotonic...")
val_preds_all = pd.Series(index=train_proc[val_mask].index, dtype=float)
for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    bp = best_params[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')
    p = {k: v for k, v in bp.items() if k != 'best_iteration'}
    p['random_seed'] = best_seeds[regime]; p['early_stopping_rounds'] = 100; p['verbose'] = False
    m = CatBoostRegressor(**p)
    if use_log:
        m.fit(X_tr, hw_transform(y_tr), eval_set=(X_va, hw_transform(y_va)))
        raw = np.clip(hw_inv(m.predict(X_va)), 0, 1)
    else:
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        raw = np.clip(m.predict(X_va), 0, 1)
    # Refit isotonic with best seed
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    iso.fit(raw, y_va)
    cal = iso.predict(raw)
    iso_models[regime] = iso
    regime_val_r2[regime] = r2_score(y_va, cal)
    val_preds_all.loc[rd['val_idx'][rd['val_idx']].index] = cal

overall_val_r2 = r2_score(train_proc.loc[val_mask, 'demand'], val_preds_all)
print(f"  Overall val R² (best seeds + isotonic): {overall_val_r2:.6f}")

# =============================================================================
# STEP 7 — FINAL TRAINING (full data, best seed, refit isotonic in-sample)
# =============================================================================
print("\n[STEP 7] Final training on full data...")
final_models = {}
final_isos = {}

for regime in ['Highway', 'Residential', 'Street']:
    r_mask = train_proc['_regime'] == regime
    X_full = train_proc.loc[r_mask, feature_cols]
    y_full = train_proc.loc[r_mask, 'demand']
    use_log = (regime == 'Highway')
    bp = best_params[regime]
    p = {k: v for k, v in bp.items() if k != 'best_iteration'}
    p['random_seed'] = best_seeds[regime]
    p['iterations'] = bp['best_iteration']
    p['verbose'] = False
    m = CatBoostRegressor(**p)
    if use_log:
        m.fit(X_full, hw_transform(y_full))
        raw = np.clip(hw_inv(m.predict(X_full)), 0, 1)
    else:
        m.fit(X_full, y_full)
        raw = np.clip(m.predict(X_full), 0, 1)
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    iso.fit(raw, y_full)
    final_models[regime] = m
    final_isos[regime] = iso
    print(f"  {regime}: trained on {len(X_full)} rows, seed={best_seeds[regime]}, iter={bp['best_iteration']}")

# =============================================================================
# STEP 8 — GENERATE SUBMISSION
# =============================================================================
print("\n[STEP 8] Generating submission...")
test_preds = np.zeros(len(test_proc))
for regime in ['Highway', 'Residential', 'Street']:
    r_mask = test_proc['_regime'] == regime
    X_te = test_proc.loc[r_mask, feature_cols]
    use_log = (regime == 'Highway')
    m, iso = final_models[regime], final_isos[regime]
    if use_log:
        raw = np.clip(hw_inv(m.predict(X_te)), 0, 1)
    else:
        raw = np.clip(m.predict(X_te), 0, 1)
    cal = np.clip(iso.predict(raw), 0, 1)
    test_preds[r_mask.values] = cal
    print(f"  {regime}: {r_mask.sum()} test rows")

test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
submission = pd.DataFrame({'Index': test_orig['Index'], 'demand': test_preds})
assert submission.shape == (41778, 2)
assert list(submission.columns) == ["Index", "demand"]
assert submission["Index"].equals(test_orig["Index"])
submission.to_csv(r'd:\gridathon\submission_v4.csv', index=False)

# =============================================================================
# FINAL REPORT
# =============================================================================
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
for regime in ['Highway', 'Residential', 'Street']:
    bp = best_params[regime]
    print(f"\n  {regime}:")
    print(f"    Params: depth={bp['depth']}, iter={bp['iterations']}(early={bp['best_iteration']}), "
          f"lr={bp['learning_rate']:.6f}, l2={bp['l2_leaf_reg']}, "
          f"bag={bp['bagging_temperature']:.3f}, rstr={bp['random_strength']:.3f}, "
          f"leaf={bp['min_data_in_leaf']}, colsample={bp['colsample_bylevel']:.3f}")
    print(f"    Best seed: {best_seeds[regime]}")
    print(f"    Val R² (with isotonic): {regime_val_r2[regime]:.6f}")
print(f"\n  Overall combined validation R²: {overall_val_r2:.6f}")
print(f"\n  SAVED: submission_v4.csv")
print("=" * 80)
