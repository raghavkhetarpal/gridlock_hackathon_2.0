# train.py — Strong regularization, no isotonic, 5-seed ensemble.
# Predicts traffic demand per regime (Highway/Residential/Street) using
# CatBoost + Optuna, validated on Day 48 late + Day 49.

# ── Imports ──────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import geohash2
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
import optuna
import warnings
import os

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Config ───────────────────────────────────────────────────────────────────
TRAIN_PATH = os.path.join('dataset', 'train.csv')
TEST_PATH  = os.path.join('dataset', 'test.csv')
OUT_PATH   = 'submission_final.csv'

OPTUNA_TRIALS = 60
ENSEMBLE_SEEDS = [42, 52, 72, 102, 123]

# Highway demand is right-skewed; log-transform stabilizes training
def log_transform(y):   return np.log1p(y * 5)
def inv_transform(z):   return np.expm1(z) / 5

# ── Feature Engineering ─────────────────────────────────────────────────────
print("[1] Feature engineering")

if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
    raise FileNotFoundError(
        f"Could not find training or testing data at: '{TRAIN_PATH}' / '{TEST_PATH}'\n"
        "Please place 'train.csv' and 'test.csv' in the 'dataset' directory."
    )

train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)
train.columns = train.columns.str.strip().str.lower().str.replace(' ', '_')
test.columns  = test.columns.str.strip().str.lower().str.replace(' ', '_')

# Decode geohash to lat/lon
all_gh = pd.concat([train['geohash'], test['geohash']]).unique()
gh_coords = {}
for gh in all_gh:
    try:
        lat, lon = geohash2.decode(gh)
        gh_coords[gh] = (float(lat), float(lon))
    except:
        gh_coords[gh] = (np.nan, np.nan)
coord_df = pd.DataFrame.from_dict(gh_coords, orient='index', columns=['latitude', 'longitude'])

for df in [train, test]:
    df['latitude']  = df['geohash'].map(coord_df['latitude'])
    df['longitude'] = df['geohash'].map(coord_df['longitude'])

# Time features from "H:M" timestamp
for df in [train, test]:
    parts = df['timestamp'].astype(str).str.split(':')
    df['hour']   = parts.str[0].astype(int)
    df['minute'] = parts.str[1].astype(int)
    total_min = df['hour'] * 60 + df['minute']
    df['time_sin'] = np.sin(2 * np.pi * total_min / 1440)
    df['time_cos'] = np.cos(2 * np.pi * total_min / 1440)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['is_peak_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)

# Geohash prefix features
for df in [train, test]:
    df['geo_l3'] = df['geohash'].str[:3]
    df['geo_l4'] = df['geohash'].str[:4]
    df['geo_l5'] = df['geohash'].str[:5]

# Missing-value flags before imputation
for df in [train, test]:
    df['temp_missing']     = df['temperature'].isnull().astype(int)
    df['weather_missing']  = df['weather'].isnull().astype(int)
    df['roadtype_missing'] = df['roadtype'].isnull().astype(int)

# Impute temperature: per-geohash median, fallback global
geo_temp_med = train.groupby('geohash')['temperature'].median()
global_temp  = train['temperature'].median()
for df in [train, test]:
    mask = df['temperature'].isnull()
    df.loc[mask, 'temperature'] = df.loc[mask, 'geohash'].map(geo_temp_med)
    df['temperature'] = df['temperature'].fillna(global_temp)

# Impute weather: per-geohash mode, fallback global
geo_weather = train[train['weather'].notna()].groupby('geohash')['weather'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
global_weather = train['weather'].mode().iloc[0]
for df in [train, test]:
    mask = df['weather'].isnull()
    df.loc[mask, 'weather'] = df.loc[mask, 'geohash'].map(geo_weather)
    df['weather'] = df['weather'].fillna(global_weather)

# Impute roadtype: per-geohash mode, fallback global
geo_rt = train[train['roadtype'].notna()].groupby('geohash')['roadtype'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
global_rt = train['roadtype'].mode().iloc[0]
for df in [train, test]:
    mask = df['roadtype'].isnull()
    df.loc[mask, 'roadtype'] = df.loc[mask, 'geohash'].map(geo_rt)
    df['roadtype'] = df['roadtype'].fillna(global_rt)

# One-hot encode roadtype and weather
for prefix, col in [('roadtype', 'roadtype'), ('weather', 'weather')]:
    tr_dum = pd.get_dummies(train[col], prefix=prefix).astype(int)
    te_dum = pd.get_dummies(test[col], prefix=prefix).astype(int)
    for c in tr_dum.columns:
        if c not in te_dum.columns:
            te_dum[c] = 0
    te_dum = te_dum[tr_dum.columns]
    train = pd.concat([train, tr_dum], axis=1)
    test  = pd.concat([test, te_dum], axis=1)

# Binary features
for df in [train, test]:
    df['largevehicles_allowed'] = (df['largevehicles'] == 'Allowed').astype(int)
    df['landmarks_yes'] = (df['landmarks'] == 'Yes').astype(int)
    df['numberoflanes'] = df['numberoflanes'].fillna(df['numberoflanes'].median())

# Target encoding: global mean from training rows only (Day 48 hours 0-15)
# Using training-only means avoids leaking validation signal into features
print("  Target encoding (train-only global mean)")
train_day = train['day'].values.copy()
train_hour_vals = train['hour'].values.copy()
encoding_mask = (train_day == 48) & (train_hour_vals < 16)
train_enc = train[encoding_mask]
grand_mean = train_enc['demand'].mean()

for col in ['geohash', 'geo_l3', 'geo_l4', 'geo_l5']:
    te_name = f'{col}_te'
    te_map = train_enc.groupby(col)['demand'].mean()
    train[te_name] = train[col].map(te_map).fillna(grand_mean)
    test[te_name]  = test[col].map(te_map).fillna(grand_mean)

# Save day before dropping, needed for validation split
day_vals = train['day'].values.copy()

# Drop raw string columns
drop = ['index', 'geohash', 'timestamp', 'day', 'roadtype', 'weather',
        'largevehicles', 'landmarks', 'geo_l3', 'geo_l4', 'geo_l5']
demand_col = train['demand'].copy()
train = train.drop(columns=[c for c in drop + ['demand'] if c in train.columns])
test  = test.drop(columns=[c for c in drop if c in test.columns])
train['demand'] = demand_col.values
train['day'] = day_vals

# Regime labels from one-hot columns
for df in [train, test]:
    df['_regime'] = 'Residential'
    df.loc[df['roadtype_Highway'] == 1, '_regime'] = 'Highway'
    df.loc[df['roadtype_Street'] == 1, '_regime'] = 'Street'

features = [c for c in train.columns if c not in ['demand', 'day', '_regime']]
print(f"  {len(features)} features, train={len(train)}, test={len(test)}")

# ── Validation Split ────────────────────────────────────────────────────────
# Hold out Day 48 evening + all Day 49 to avoid overfitting a single day
print("[2] Validation split")

is_val = (train['day'] == 49) | ((train['day'] == 48) & (train['hour'] >= 16))
is_trn = ~is_val
print(f"  Train: {is_trn.sum()}, Val: {is_val.sum()}")

# ── Regime Splitting ────────────────────────────────────────────────────────
print("[3] Regime split")

regimes = {}
for r in ['Highway', 'Residential', 'Street']:
    r_all = train['_regime'] == r
    t, v = is_trn & r_all, is_val & r_all
    regimes[r] = {
        'X_tr': train.loc[t, features], 'y_tr': train.loc[t, 'demand'],
        'X_va': train.loc[v, features], 'y_va': train.loc[v, 'demand'],
        'va_idx': v,
    }
    print(f"  {r}: train={t.sum()}, val={v.sum()}")

# ── Optuna Tuning (strong regularization) ───────────────────────────────────
# Shallow trees, high L2, row/column subsampling to prevent memorization
print(f"[4] Optuna tuning ({OPTUNA_TRIALS} trials per regime)")

best_params = {}
for r in ['Highway', 'Residential', 'Street']:
    rd = regimes[r]
    X_tr, y_tr = rd['X_tr'], rd['y_tr']
    X_va, y_va = rd['X_va'], rd['y_va']
    use_log = (r == 'Highway')

    if use_log:
        z_tr, z_va = log_transform(y_tr), log_transform(y_va)

    def objective(trial):
        p = {
            'depth':             trial.suggest_int('depth', 2, 5),
            'iterations':        trial.suggest_int('iterations', 200, 2000, step=100),
            'learning_rate':     trial.suggest_float('learning_rate', 0.005, 0.08, log=True),
            'l2_leaf_reg':       trial.suggest_int('l2_leaf_reg', 5, 30),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_strength':   trial.suggest_float('random_strength', 0.5, 3.0),
            'min_data_in_leaf':  trial.suggest_int('min_data_in_leaf', 10, 50),
            'subsample':         trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.5, 1.0),
            'random_seed': 52, 'early_stopping_rounds': 50, 'verbose': False,
        }
        m = CatBoostRegressor(**p)
        if use_log:
            m.fit(X_tr, z_tr, eval_set=(X_va, z_va))
            pred = np.clip(inv_transform(m.predict(X_va)), 0, 1)
        else:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            pred = np.clip(m.predict(X_va), 0, 1)
        trial.set_user_attr('best_iter', m.get_best_iteration())
        return r2_score(y_va, pred)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
    bp = study.best_params
    bp['best_iteration'] = study.best_trial.user_attrs['best_iter']
    best_params[r] = bp
    print(f"  {r}: R2={study.best_value:.6f}")

# ── Validation R2 (no isotonic) ─────────────────────────────────────────────
# Raw CatBoost predictions — no post-hoc calibration
print("[5] Validation R2 (no isotonic)")

regime_r2 = {}
for r in ['Highway', 'Residential', 'Street']:
    rd = regimes[r]
    bp = best_params[r]
    X_tr, y_tr, X_va, y_va = rd['X_tr'], rd['y_tr'], rd['X_va'], rd['y_va']
    use_log = (r == 'Highway')
    p = {k: v for k, v in bp.items() if k != 'best_iteration'}
    p.update({'random_seed': 52, 'early_stopping_rounds': 50, 'verbose': False})
    m = CatBoostRegressor(**p)
    if use_log:
        m.fit(X_tr, log_transform(y_tr), eval_set=(X_va, log_transform(y_va)))
        raw = np.clip(inv_transform(m.predict(X_va)), 0, 1)
    else:
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        raw = np.clip(m.predict(X_va), 0, 1)
    regime_r2[r] = r2_score(y_va, raw)
    print(f"  {r}: R2={regime_r2[r]:.6f}")

# ── 5-Seed Ensemble Validation ──────────────────────────────────────────────
# Average predictions across 5 seeds to reduce variance
print("[6] 5-seed ensemble validation")

val_preds_all = pd.Series(index=train[is_val].index, dtype=float)
regime_ens_r2 = {}

for r in ['Highway', 'Residential', 'Street']:
    rd = regimes[r]
    bp = best_params[r]
    X_tr, y_tr, X_va, y_va = rd['X_tr'], rd['y_tr'], rd['X_va'], rd['y_va']
    use_log = (r == 'Highway')

    preds = []
    for s in ENSEMBLE_SEEDS:
        p = {k: v for k, v in bp.items() if k != 'best_iteration'}
        p.update({'random_seed': s, 'early_stopping_rounds': 50, 'verbose': False})
        m = CatBoostRegressor(**p)
        if use_log:
            m.fit(X_tr, log_transform(y_tr), eval_set=(X_va, log_transform(y_va)))
            pred = np.clip(inv_transform(m.predict(X_va)), 0, 1)
        else:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
            pred = np.clip(m.predict(X_va), 0, 1)
        preds.append(pred)

    avg = np.mean(preds, axis=0)
    regime_ens_r2[r] = r2_score(y_va, avg)
    val_preds_all.loc[rd['va_idx'][rd['va_idx']].index] = avg
    print(f"  {r}: ensemble R2={regime_ens_r2[r]:.6f}")

overall_r2 = r2_score(train.loc[is_val, 'demand'], val_preds_all)
print(f"  Overall ensemble R2: {overall_r2:.6f}")

# ── Final Training (5 seeds on full data, averaged) ─────────────────────────
print("[7] Final training (5 seeds x 3 regimes on full data)")

test_preds = np.zeros(len(test))
for r in ['Highway', 'Residential', 'Street']:
    mask_tr = train['_regime'] == r
    mask_te = test['_regime'] == r
    X_full, y_full = train.loc[mask_tr, features], train.loc[mask_tr, 'demand']
    X_te = test.loc[mask_te, features]
    use_log = (r == 'Highway')
    bp = best_params[r]

    preds = []
    for s in ENSEMBLE_SEEDS:
        p = {k: v for k, v in bp.items() if k != 'best_iteration'}
        p.update({'random_seed': s, 'iterations': bp['best_iteration'], 'verbose': False})
        m = CatBoostRegressor(**p)
        if use_log:
            m.fit(X_full, log_transform(y_full))
            pred = np.clip(inv_transform(m.predict(X_te)), 0, 1)
        else:
            m.fit(X_full, y_full)
            pred = np.clip(m.predict(X_te), 0, 1)
        preds.append(pred)

    test_preds[mask_te.values] = np.mean(preds, axis=0)
    print(f"  {r}: {mask_te.sum()} test rows, 5 seeds averaged")

# ── Submission ──────────────────────────────────────────────────────────────
print("[8] Saving submission")

test_orig = pd.read_csv(TEST_PATH)
sub = pd.DataFrame({'Index': test_orig['Index'], 'demand': test_preds})
assert sub.shape == (41778, 2)
assert sub['Index'].equals(test_orig['Index'])
sub.to_csv(OUT_PATH, index=False)

# ── Report ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
for r in ['Highway', 'Residential', 'Street']:
    bp = best_params[r]
    print(f"{r}: depth={bp['depth']}, iter={bp['best_iteration']}, "
          f"lr={bp['learning_rate']:.4f}, l2={bp['l2_leaf_reg']}, "
          f"subsample={bp['subsample']:.3f}, "
          f"ensemble_R2={regime_ens_r2[r]:.6f}")
print(f"Overall validation R2 (5-seed, no isotonic): {overall_r2:.6f}")
print(f"Saved {OUT_PATH} ({len(sub)} rows)")
print("=" * 60)
