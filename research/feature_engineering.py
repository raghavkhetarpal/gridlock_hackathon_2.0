import pandas as pd
import numpy as np
import geohash2
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING PIPELINE")
print("=" * 80)

# ============================================================
# 0. Load data + is_max_demand flag BEFORE anything else
# ============================================================
print("\n[0] Loading data...")
train = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test = pd.read_csv(r'd:\gridathon\dataset\test.csv')

train['is_max_demand'] = (train['demand'] == 1.0).astype(int)
test['is_max_demand'] = 0

print(f"  Train shape: {train.shape}, Test shape: {test.shape}")
print(f"  is_max_demand in train: {train['is_max_demand'].sum()} rows")

# ============================================================
# 1. Normalize column names
# ============================================================
print("\n[1] Normalizing column names...")
train.columns = train.columns.str.strip().str.lower().str.replace(' ', '_')
test.columns = test.columns.str.strip().str.lower().str.replace(' ', '_')
print(f"  Train cols: {list(train.columns)}")
print(f"  Test cols:  {list(test.columns)}")

# ============================================================
# 2. Geohash decoding + prefix features
# ============================================================
print("\n[2] Decoding geohash to lat/lon + prefix features...")

def decode_geohash(gh):
    try:
        lat, lon = geohash2.decode(gh)
        return float(lat), float(lon)
    except:
        return np.nan, np.nan

# Decode unique geohashes first (efficient)
all_geohashes = pd.concat([train['geohash'], test['geohash']]).unique()
gh_decoded = {gh: decode_geohash(gh) for gh in all_geohashes}
gh_df = pd.DataFrame.from_dict(gh_decoded, orient='index', columns=['latitude', 'longitude'])

train['latitude'] = train['geohash'].map(gh_df['latitude'])
train['longitude'] = train['geohash'].map(gh_df['longitude'])
test['latitude'] = test['geohash'].map(gh_df['latitude'])
test['longitude'] = test['geohash'].map(gh_df['longitude'])

# Geohash prefix features
for prefix_len, col_name in [(3, 'geo_l3'), (4, 'geo_l4'), (5, 'geo_l5')]:
    train[col_name] = train['geohash'].str[:prefix_len]
    test[col_name] = test['geohash'].str[:prefix_len]

print(f"  Lat range: [{train['latitude'].min():.4f}, {train['latitude'].max():.4f}]")
print(f"  Lon range: [{train['longitude'].min():.4f}, {train['longitude'].max():.4f}]")
print(f"  geo_l3 unique: {train['geo_l3'].nunique()}, geo_l4 unique: {train['geo_l4'].nunique()}, geo_l5 unique: {train['geo_l5'].nunique()}")

# ============================================================
# 3. Timestamp features
# ============================================================
print("\n[3] Extracting timestamp features...")

def extract_time_features(df):
    parts = df['timestamp'].astype(str).str.split(':')
    df['hour'] = parts.str[0].astype(int)
    df['minute'] = parts.str[1].astype(int)
    
    minutes_in_day = df['hour'] * 60 + df['minute']
    df['time_sin'] = np.sin(2 * np.pi * minutes_in_day / 1440)
    df['time_cos'] = np.cos(2 * np.pi * minutes_in_day / 1440)
    
    df['is_peak_hour'] = df['hour'].isin([11, 12, 13]).astype(int)
    df['is_low_hour'] = df['hour'].isin([17, 18, 19, 20]).astype(int)
    return df

train = extract_time_features(train)
test = extract_time_features(test)

print(f"  Hour range: [{train['hour'].min()}, {train['hour'].max()}]")
print(f"  Minute unique: {sorted(train['minute'].unique())}")
print(f"  is_peak_hour: {train['is_peak_hour'].sum()} rows")
print(f"  is_low_hour: {train['is_low_hour'].sum()} rows")

# ============================================================
# 4. Day features
# ============================================================
print("\n[4] Creating day features...")
train['is_day_49'] = (train['day'] == 49).astype(int)
test['is_day_49'] = (test['day'] == 49).astype(int)

print(f"  Train is_day_49 distribution: {train['is_day_49'].value_counts().to_dict()}")
print(f"  Test is_day_49 distribution: {test['is_day_49'].value_counts().to_dict()}")

# ============================================================
# 5. Missingness indicator flags BEFORE imputing
# ============================================================
print("\n[5] Creating missingness indicator flags...")
train['temp_missing'] = train['temperature'].isnull().astype(int)
test['temp_missing'] = test['temperature'].isnull().astype(int)

train['weather_missing'] = train['weather'].isnull().astype(int)
test['weather_missing'] = test['weather'].isnull().astype(int)

train['roadtype_missing'] = train['roadtype'].isnull().astype(int)
test['roadtype_missing'] = test['roadtype'].isnull().astype(int)

print(f"  Train temp_missing: {train['temp_missing'].sum()}, weather_missing: {train['weather_missing'].sum()}, roadtype_missing: {train['roadtype_missing'].sum()}")
print(f"  Test  temp_missing: {test['temp_missing'].sum()}, weather_missing: {test['weather_missing'].sum()}, roadtype_missing: {test['roadtype_missing'].sum()}")

# ============================================================
# 6. Impute missing values (fit on train, apply to test)
# ============================================================
print("\n[6] Imputing missing values...")

# --- Temperature: median per geohash, fallback global median ---
train_temp_median_by_geo = train.groupby('geohash')['temperature'].median()
global_temp_median = train['temperature'].median()

def impute_temperature(df, median_map, fallback):
    mask = df['temperature'].isnull()
    df.loc[mask, 'temperature'] = df.loc[mask, 'geohash'].map(median_map)
    # Still null? use global fallback
    df['temperature'] = df['temperature'].fillna(fallback)
    return df

train = impute_temperature(train, train_temp_median_by_geo, global_temp_median)
test = impute_temperature(test, train_temp_median_by_geo, global_temp_median)

print(f"  After temp impute - Train nulls: {train['temperature'].isnull().sum()}, Test nulls: {test['temperature'].isnull().sum()}")

# --- Weather: mode per geohash, fallback global mode ---
train_weather_mode_by_geo = train[train['weather'].notna()].groupby('geohash')['weather'].agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
global_weather_mode = train['weather'].mode().iloc[0]

def impute_categorical(df, col, mode_map, fallback):
    mask = df[col].isnull()
    df.loc[mask, col] = df.loc[mask, 'geohash'].map(mode_map)
    df[col] = df[col].fillna(fallback)
    return df

train = impute_categorical(train, 'weather', train_weather_mode_by_geo, global_weather_mode)
test = impute_categorical(test, 'weather', train_weather_mode_by_geo, global_weather_mode)

print(f"  After weather impute - Train nulls: {train['weather'].isnull().sum()}, Test nulls: {test['weather'].isnull().sum()}")

# --- RoadType: mode per geohash, fallback global mode ---
train_roadtype_mode_by_geo = train[train['roadtype'].notna()].groupby('geohash')['roadtype'].agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
global_roadtype_mode = train['roadtype'].mode().iloc[0]

train = impute_categorical(train, 'roadtype', train_roadtype_mode_by_geo, global_roadtype_mode)
test = impute_categorical(test, 'roadtype', train_roadtype_mode_by_geo, global_roadtype_mode)

print(f"  After roadtype impute - Train nulls: {train['roadtype'].isnull().sum()}, Test nulls: {test['roadtype'].isnull().sum()}")

# ============================================================
# 7. Encode categoricals
# ============================================================
print("\n[7] Encoding categoricals...")

# One-hot encode roadtype and weather (drop_first=False)
train_roadtype_dummies = pd.get_dummies(train['roadtype'], prefix='roadtype', drop_first=False).astype(int)
test_roadtype_dummies = pd.get_dummies(test['roadtype'], prefix='roadtype', drop_first=False).astype(int)

train_weather_dummies = pd.get_dummies(train['weather'], prefix='weather', drop_first=False).astype(int)
test_weather_dummies = pd.get_dummies(test['weather'], prefix='weather', drop_first=False).astype(int)

# Ensure test has same columns as train for dummies
for col in train_roadtype_dummies.columns:
    if col not in test_roadtype_dummies.columns:
        test_roadtype_dummies[col] = 0
for col in train_weather_dummies.columns:
    if col not in test_weather_dummies.columns:
        test_weather_dummies[col] = 0

# Reorder test columns to match train
test_roadtype_dummies = test_roadtype_dummies[train_roadtype_dummies.columns]
test_weather_dummies = test_weather_dummies[train_weather_dummies.columns]

train = pd.concat([train, train_roadtype_dummies, train_weather_dummies], axis=1)
test = pd.concat([test, test_roadtype_dummies, test_weather_dummies], axis=1)

# Binary encode largevehicles and landmarks
train['largevehicles_allowed'] = (train['largevehicles'] == 'Allowed').astype(int)
test['largevehicles_allowed'] = (test['largevehicles'] == 'Allowed').astype(int)

train['landmarks_yes'] = (train['landmarks'] == 'Yes').astype(int)
test['landmarks_yes'] = (test['landmarks'] == 'Yes').astype(int)

print(f"  Roadtype dummies: {list(train_roadtype_dummies.columns)}")
print(f"  Weather dummies: {list(train_weather_dummies.columns)}")
print(f"  largevehicles_allowed: {train['largevehicles_allowed'].value_counts().to_dict()}")
print(f"  landmarks_yes: {train['landmarks_yes'].value_counts().to_dict()}")

# ============================================================
# 8. Target encoding (fit on Day 48 only)
# ============================================================
print("\n[8] Target encoding (fit on Day 48 only)...")

train_day48 = train[train['day'] == 48]
global_mean_demand_d48 = train_day48['demand'].mean()
print(f"  Global mean demand (Day 48): {global_mean_demand_d48:.6f}")

te_cols = ['geohash', 'geo_l3', 'geo_l4', 'geo_l5']
te_maps = {}

for col in te_cols:
    te_map = train_day48.groupby(col)['demand'].mean()
    te_maps[col] = te_map
    te_col_name = f'{col}_te'
    
    # For Day 48 train rows: use their own TE value directly
    # For Day 49 train rows + test: map from Day 48 stats
    train[te_col_name] = train[col].map(te_map)
    test[te_col_name] = test[col].map(te_map)

print(f"  TE maps sizes: geohash={len(te_maps['geohash'])}, geo_l3={len(te_maps['geo_l3'])}, geo_l4={len(te_maps['geo_l4'])}, geo_l5={len(te_maps['geo_l5'])}")

# Handle unseen geohashes in test with hierarchical fallback
unseen_geo_mask_test = test['geohash_te'].isnull()
print(f"  Test unseen geohash count: {unseen_geo_mask_test.sum()}")

if unseen_geo_mask_test.sum() > 0:
    # Fallback: geo_l5 → geo_l4 → global mean
    test.loc[unseen_geo_mask_test, 'geohash_te'] = test.loc[unseen_geo_mask_test, 'geo_l5_te']
    still_null = test['geohash_te'].isnull()
    if still_null.sum() > 0:
        test.loc[still_null, 'geohash_te'] = test.loc[still_null, 'geo_l4_te']
        still_null = test['geohash_te'].isnull()
        if still_null.sum() > 0:
            test.loc[still_null, 'geohash_te'] = global_mean_demand_d48
    print(f"  After fallback - Test geohash_te nulls: {test['geohash_te'].isnull().sum()}")

# Handle unseen values in train Day 49 rows with same fallback
for col in te_cols:
    te_col_name = f'{col}_te'
    null_mask_train = train[te_col_name].isnull()
    if null_mask_train.sum() > 0:
        train.loc[null_mask_train, te_col_name] = global_mean_demand_d48
        print(f"  Filled {null_mask_train.sum()} nulls in train {te_col_name}")

# Also fill any remaining test TE nulls for geo_l3/l4/l5
for col in ['geo_l3_te', 'geo_l4_te', 'geo_l5_te']:
    null_mask_test = test[col].isnull()
    if null_mask_test.sum() > 0:
        test.loc[null_mask_test, col] = global_mean_demand_d48
        print(f"  Filled {null_mask_test.sum()} nulls in test {col}")

# ============================================================
# 9. Drop original columns
# ============================================================
print("\n[9] Dropping original columns...")

cols_to_drop = ['index', 'geohash', 'timestamp', 'day', 'roadtype', 'weather', 
                'largevehicles', 'landmarks', 'geo_l3', 'geo_l4', 'geo_l5']

# Separate demand before dropping
train_demand = train['demand'].copy()

train_processed = train.drop(columns=[c for c in cols_to_drop + ['demand'] if c in train.columns])
test_processed = test.drop(columns=[c for c in cols_to_drop if c in test.columns])

print(f"  Dropped columns: {cols_to_drop}")

# ============================================================
# 10. Final validation
# ============================================================
print("\n" + "=" * 80)
print("[10] FINAL VALIDATION")
print("=" * 80)

print(f"\n  Train processed shape: {train_processed.shape}")
print(f"  Test processed shape:  {test_processed.shape}")

print(f"\n  Train nulls remaining: {train_processed.isnull().sum().sum()}")
print(f"  Test nulls remaining:  {test_processed.isnull().sum().sum()}")

if train_processed.isnull().sum().sum() > 0:
    print("\n  WARNING: Train still has nulls!")
    print(train_processed.isnull().sum()[train_processed.isnull().sum() > 0])

if test_processed.isnull().sum().sum() > 0:
    print("\n  WARNING: Test still has nulls!")
    print(test_processed.isnull().sum()[test_processed.isnull().sum() > 0])

print(f"\n  All final feature names ({len(train_processed.columns)}):")
for i, col in enumerate(train_processed.columns):
    print(f"    {i+1:3d}. {col}")

# Confirm test has exactly the same columns as train
train_cols_set = set(train_processed.columns)
test_cols_set = set(test_processed.columns)
print(f"\n  Columns in train but not test: {train_cols_set - test_cols_set}")
print(f"  Columns in test but not train: {test_cols_set - train_cols_set}")

# ============================================================
# Save processed data
# ============================================================
print("\n[SAVE] Saving processed data...")

# Re-attach demand to train
train_processed['demand'] = train_demand.values

train_processed.to_csv(r'd:\gridathon\dataset\train_processed.csv', index=False)
test_processed.to_csv(r'd:\gridathon\dataset\test_processed.csv', index=False)

print(f"  Saved train_processed.csv: {train_processed.shape}")
print(f"  Saved test_processed.csv:  {test_processed.shape}")

print(f"\n  Train first 3 rows:")
print(train_processed.head(3).to_string())
print(f"\n  Test first 3 rows:")
print(test_processed.head(3).to_string())

print("\n" + "=" * 80)
print("FEATURE ENGINEERING COMPLETE!")
print("=" * 80)
