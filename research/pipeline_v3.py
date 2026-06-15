import pandas as pd
import numpy as np
import geohash2
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
import optuna
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 80)
print("PIPELINE V3 — STRONGER REGULARIZATION, NO ISOTONIC, SEED ENSEMBLE")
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

# =============================================================================
# CHANGE 4 — Geohash target encoding: global mean from training rows only
# =============================================================================
print("  Target encoding geohash (global mean, train-only)...")

# We'll define train rows = Day 48 hours 0-15 (the actual training split)
# But we need day/hour columns before dropping them
train_day = train_raw['day'].values
train_hour = train_raw['hour'].values

# Training rows for encoding = Day 48, hours 0-15
encoding_mask = (train_day == 48) & (train_hour < 16)
train_encoding = train_raw[encoding_mask]
grand_mean = train_encoding['demand'].mean()

for col in ['geohash', 'geo_l3', 'geo_l4', 'geo_l5']:
    te_name = f'{col}_te'
    te_map = train_encoding.groupby(col)['demand'].mean()
    train_raw[te_name] = train_raw[col].map(te_map).fillna(grand_mean)
    test_raw[te_name] = test_raw[col].map(te_map).fillna(grand_mean)

# Drop original string columns
drop_cols = ['index', 'geohash', 'timestamp', 'day', 'roadtype', 'weather',
             'largevehicles', 'landmarks', 'geo_l3', 'geo_l4', 'geo_l5']

demand = train_raw['demand'].copy()
train_proc = train_raw.drop(columns=[c for c in drop_cols + ['demand'] if c in train_raw.columns])
test_proc = test_raw.drop(columns=[c for c in drop_cols if c in test_raw.columns])
train_proc['demand'] = demand.values
train_proc['day'] = train_day

# Recover regime from dummies
train_proc['_regime'] = 'Residential'
train_proc.loc[train_proc['roadtype_Highway'] == 1, '_regime'] = 'Highway'
train_proc.loc[train_proc['roadtype_Street'] == 1, '_regime'] = 'Street'

test_proc['_regime'] = 'Residential'
test_proc.loc[test_proc['roadtype_Highway'] == 1, '_regime'] = 'Highway'
test_proc.loc[test_proc['roadtype_Street'] == 1, '_regime'] = 'Street'

print(f"  Train shape: {train_proc.shape}, Test shape: {test_proc.shape}")

# =============================================================================
# STEP 2 — VALIDATION SPLIT (Day 49 + Day 48 hours >= 16)
# =============================================================================
print("\n[STEP 2] Validation split...")

is_day49 = train_proc['day'] == 49
is_day48_late = (train_proc['day'] == 48) & (train_proc['hour'] >= 16)
val_mask = is_day49 | is_day48_late
train_mask = ~val_mask

print(f"  Train rows: {train_mask.sum()}, Val rows: {val_mask.sum()}")

# =============================================================================
# STEP 3 — REGIME SPLITTING
# =============================================================================
print("\n[STEP 3] Regime splitting...")

feature_cols = [c for c in train_proc.columns if c not in ['demand', 'day', '_regime']]

regimes = {}
for regime in ['Highway', 'Residential', 'Street']:
    r_mask_all = train_proc['_regime'] == regime
    r_tr = train_mask & r_mask_all
    r_va = val_mask & r_mask_all

    regimes[regime] = {
        'X_train': train_proc.loc[r_tr, feature_cols],
        'y_train': train_proc.loc[r_tr, 'demand'],
        'X_val': train_proc.loc[r_va, feature_cols],
        'y_val': train_proc.loc[r_va, 'demand'],
        'train_idx': r_tr, 'val_idx': r_va,
    }
    print(f"  {regime}: train={r_tr.sum()}, val={r_va.sum()}")

# =============================================================================
# STEP 4 — OPTUNA TUNING (60 trials, stronger regularization)
# =============================================================================
print("\n[STEP 4] Optuna tuning (60 trials per regime, strong regularization)...")

def hw_transform(y): return np.log1p(y * 5)
def hw_inv(z): return np.expm1(z) / 5

best_params = {}

for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')

    if use_log:
        z_tr = hw_transform(y_tr)
        z_va = hw_transform(y_va)

    def objective(trial):
        params = {
            'depth': trial.suggest_int('depth', 2, 5),
            'iterations': trial.suggest_int('iterations', 200, 2000, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.08, log=True),
            'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 5, 30),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_strength': trial.suggest_float('random_strength', 0.5, 3.0),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 10, 50),
            'subsample': trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.5, 1.0),
            'random_seed': 52,
            'early_stopping_rounds': 50,
            'verbose': False,
        }

        model = CatBoostRegressor(**params)
        if use_log:
            model.fit(X_tr, z_tr, eval_set=(X_va, z_va))
            pred = np.clip(hw_inv(model.predict(X_va)), 0, 1)
        else:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            pred = np.clip(model.predict(X_va), 0, 1)

        trial.set_user_attr('best_iteration', model.get_best_iteration())
        return r2_score(y_va, pred)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=60, show_progress_bar=True)

    bp = study.best_params
    bp['best_iteration'] = study.best_trial.user_attrs['best_iteration']
    best_params[regime] = bp
    print(f"  {regime}: R²={study.best_value:.6f}, params={bp}")

# =============================================================================
# STEP 5 — VALIDATION R² (NO isotonic — raw predictions)
# =============================================================================
print("\n[STEP 5] Validation R² with best params (no isotonic)...")

regime_val_r2 = {}

for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    bp = best_params[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')

    params = {k: v for k, v in bp.items() if k != 'best_iteration'}
    params['random_seed'] = 52
    params['early_stopping_rounds'] = 50
    params['verbose'] = False

    model = CatBoostRegressor(**params)
    if use_log:
        model.fit(X_tr, hw_transform(y_tr), eval_set=(X_va, hw_transform(y_va)))
        raw_pred = np.clip(hw_inv(model.predict(X_va)), 0, 1)
    else:
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        raw_pred = np.clip(model.predict(X_va), 0, 1)

    r2 = r2_score(y_va, raw_pred)
    regime_val_r2[regime] = r2
    print(f"  {regime}: raw R²={r2:.6f}")

# =============================================================================
# STEP 6 — SEED ENSEMBLE: VALIDATE ON VAL SET (5 seeds averaged)
# =============================================================================
print("\n[STEP 6] Seed ensemble validation (5 seeds averaged)...")

ensemble_seeds = [42, 52, 72, 102, 123]
regime_ensemble_r2 = {}

for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    bp = best_params[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')

    preds_list = []
    for s in ensemble_seeds:
        params = {k: v for k, v in bp.items() if k != 'best_iteration'}
        params['random_seed'] = s
        params['early_stopping_rounds'] = 50
        params['verbose'] = False

        model = CatBoostRegressor(**params)
        if use_log:
            model.fit(X_tr, hw_transform(y_tr), eval_set=(X_va, hw_transform(y_va)))
            pred = np.clip(hw_inv(model.predict(X_va)), 0, 1)
        else:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            pred = np.clip(model.predict(X_va), 0, 1)
        preds_list.append(pred)

    avg_pred = np.mean(preds_list, axis=0)
    r2 = r2_score(y_va, avg_pred)
    regime_ensemble_r2[regime] = r2
    print(f"  {regime}: 5-seed ensemble R²={r2:.6f} (vs single-seed {regime_val_r2[regime]:.6f})")

# Overall ensemble validation R²
val_preds_all = pd.Series(index=train_proc[val_mask].index, dtype=float)
for regime in ['Highway', 'Residential', 'Street']:
    rd = regimes[regime]
    bp = best_params[regime]
    X_tr, y_tr = rd['X_train'], rd['y_train']
    X_va, y_va = rd['X_val'], rd['y_val']
    use_log = (regime == 'Highway')

    preds_list = []
    for s in ensemble_seeds:
        params = {k: v for k, v in bp.items() if k != 'best_iteration'}
        params['random_seed'] = s
        params['early_stopping_rounds'] = 50
        params['verbose'] = False
        model = CatBoostRegressor(**params)
        if use_log:
            model.fit(X_tr, hw_transform(y_tr), eval_set=(X_va, hw_transform(y_va)))
            pred = np.clip(hw_inv(model.predict(X_va)), 0, 1)
        else:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            pred = np.clip(model.predict(X_va), 0, 1)
        preds_list.append(pred)

    avg_pred = np.mean(preds_list, axis=0)
    val_preds_all.loc[rd['val_idx'][rd['val_idx']].index] = avg_pred

y_val_all = train_proc.loc[val_mask, 'demand']
overall_val_r2 = r2_score(y_val_all, val_preds_all)
print(f"\n  Overall 5-seed ensemble validation R²: {overall_val_r2:.6f}")

# =============================================================================
# STEP 7 — FINAL TRAINING (all 5 seeds on full data, averaged)
# =============================================================================
print("\n[STEP 7] Final training (5 seeds x 3 regimes on full data)...")

test_preds = np.zeros(len(test_proc))

for regime in ['Highway', 'Residential', 'Street']:
    r_mask_train = train_proc['_regime'] == regime
    r_mask_test = test_proc['_regime'] == regime

    X_full = train_proc.loc[r_mask_train, feature_cols]
    y_full = train_proc.loc[r_mask_train, 'demand']
    X_te = test_proc.loc[r_mask_test, feature_cols]
    use_log = (regime == 'Highway')
    bp = best_params[regime]

    preds_list = []
    for s in ensemble_seeds:
        params = {k: v for k, v in bp.items() if k != 'best_iteration'}
        params['random_seed'] = s
        params['iterations'] = bp['best_iteration']
        params['verbose'] = False
        # Remove early_stopping_rounds for final full-data training
        params.pop('early_stopping_rounds', None)

        model = CatBoostRegressor(**params)
        if use_log:
            model.fit(X_full, hw_transform(y_full))
            pred = np.clip(hw_inv(model.predict(X_te)), 0, 1)
        else:
            model.fit(X_full, y_full)
            pred = np.clip(model.predict(X_te), 0, 1)
        preds_list.append(pred)

    avg_pred = np.mean(preds_list, axis=0)
    test_preds[r_mask_test.values] = avg_pred
    print(f"  {regime}: {r_mask_test.sum()} test rows, 5 seeds averaged")

# =============================================================================
# STEP 8 — SAVE SUBMISSION & REPORT
# =============================================================================
print("\n[STEP 8] Saving submission...")

test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
submission = pd.DataFrame({
    'Index': test_orig['Index'],
    'demand': test_preds
})

assert submission.shape == (41778, 2), f"Wrong shape: {submission.shape}"
assert list(submission.columns) == ["Index", "demand"]
assert submission["Index"].equals(test_orig["Index"])

submission.to_csv(r'd:\gridathon\submission_v3.csv', index=False)

print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
for regime in ['Highway', 'Residential', 'Street']:
    bp = best_params[regime]
    print(f"\n  {regime}:")
    print(f"    Best params: depth={bp['depth']}, iter={bp['iterations']}(early={bp['best_iteration']}), "
          f"lr={bp['learning_rate']:.6f}, l2={bp['l2_leaf_reg']}, "
          f"bag_temp={bp['bagging_temperature']:.3f}, rand_str={bp['random_strength']:.3f}, "
          f"min_leaf={bp['min_data_in_leaf']}, subsample={bp['subsample']:.3f}, "
          f"colsample={bp['colsample_bylevel']:.3f}")
    print(f"    Val R² (single seed, no iso): {regime_val_r2[regime]:.6f}")
    print(f"    Val R² (5-seed ensemble, no iso): {regime_ensemble_r2[regime]:.6f}")

print(f"\n  Overall combined validation R² (5-seed, no isotonic): {overall_val_r2:.6f}")
print(f"\n  SAVED: submission_v3.csv")
print("=" * 80)
