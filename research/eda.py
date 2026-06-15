import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# ============================================================
# 1. Load both files and normalize column names
# ============================================================
print("=" * 80)
print("1. LOADING DATA & NORMALIZING COLUMNS")
print("=" * 80)

train = pd.read_csv(r'd:\gridathon\dataset\train.csv')
test = pd.read_csv(r'd:\gridathon\dataset\test.csv')

train.columns = train.columns.str.strip().str.lower().str.replace(' ', '_')
test.columns = test.columns.str.strip().str.lower().str.replace(' ', '_')

print(f"Train columns: {list(train.columns)}")
print(f"Test columns:  {list(test.columns)}")

# ============================================================
# 2. Shape, dtypes, null counts side by side
# ============================================================
print("\n" + "=" * 80)
print("2. SHAPE, DTYPES, NULL COUNTS")
print("=" * 80)

print(f"\nTrain shape: {train.shape}")
print(f"Test shape:  {test.shape}")

print("\n--- Dtypes ---")
dtypes_df = pd.DataFrame({
    'train_dtype': train.dtypes,
    'test_dtype': test.dtypes if set(test.columns).issubset(set(train.columns)) else 
                  pd.Series({c: test[c].dtype if c in test.columns else 'N/A' for c in train.columns})
})
print(dtypes_df.to_string())

print("\n--- Null Counts ---")
null_df = pd.DataFrame({
    'train_nulls': train.isnull().sum(),
    'train_null_%': (train.isnull().sum() / len(train) * 100).round(2),
    'test_nulls': pd.Series({c: test[c].isnull().sum() if c in test.columns else 'N/A' for c in train.columns}),
    'test_null_%': pd.Series({c: round(test[c].isnull().sum() / len(test) * 100, 2) if c in test.columns else 'N/A' for c in train.columns})
})
print(null_df.to_string())

# ============================================================
# 3. Demand distribution + skewness + log1p comparison
# ============================================================
print("\n" + "=" * 80)
print("3. DEMAND DISTRIBUTION & SKEWNESS")
print("=" * 80)

skew_val = train['demand'].skew()
print(f"Demand skewness: {skew_val:.4f}")
print(f"Demand mean:     {train['demand'].mean():.6f}")
print(f"Demand median:   {train['demand'].median():.6f}")
print(f"Demand std:      {train['demand'].std():.6f}")
print(f"Demand min:      {train['demand'].min():.6f}")
print(f"Demand max:      {train['demand'].max():.6f}")

log_demand = np.log1p(train['demand'])
print(f"\nlog1p(demand) skewness: {log_demand.skew():.4f}")
print(f"log1p(demand) mean:     {log_demand.mean():.6f}")
print(f"log1p(demand) median:   {log_demand.median():.6f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(train['demand'], bins=100, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].set_title(f'Demand Distribution (skew={skew_val:.2f})')
axes[0].set_xlabel('demand')
axes[0].set_ylabel('Frequency')

axes[1].hist(log_demand, bins=100, color='coral', edgecolor='black', alpha=0.7)
axes[1].set_title(f'log1p(demand) Distribution (skew={log_demand.skew():.2f})')
axes[1].set_xlabel('log1p(demand)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(r'd:\gridathon\eda_demand_dist.png', dpi=150)
plt.close()
print("Saved: eda_demand_dist.png")

# ============================================================
# 4. Correlation of numerical columns with demand
# ============================================================
print("\n" + "=" * 80)
print("4. CORRELATION WITH DEMAND")
print("=" * 80)

num_cols = ['numberoflanes', 'temperature', 'demand']
corr = train[num_cols].corr()
print(corr.to_string())

print(f"\nnumberoflanes corr with demand: {train['numberoflanes'].corr(train['demand']):.4f}")
print(f"temperature corr with demand:   {train['temperature'].corr(train['demand']):.4f}")

# ============================================================
# 5. Unique value counts AND missing % for categoricals
# ============================================================
print("\n" + "=" * 80)
print("5. CATEGORICAL FEATURES: UNIQUE VALUES & MISSING %")
print("=" * 80)

cat_cols = ['roadtype', 'weather', 'largevehicles', 'landmarks', 'day']

for col in cat_cols:
    print(f"\n--- {col} ---")
    if col in train.columns:
        print(f"  TRAIN unique values: {train[col].nunique()} | Missing: {train[col].isnull().sum()} ({train[col].isnull().mean()*100:.2f}%)")
        print(f"  Train value counts:\n{train[col].value_counts(dropna=False).to_string()}")
    if col in test.columns:
        print(f"\n  TEST unique values:  {test[col].nunique()} | Missing: {test[col].isnull().sum()} ({test[col].isnull().mean()*100:.2f}%)")
        print(f"  Test value counts:\n{test[col].value_counts(dropna=False).to_string()}")

# ============================================================
# 6. Geohash analysis
# ============================================================
print("\n" + "=" * 80)
print("6. GEOHASH ANALYSIS")
print("=" * 80)

train_geo = set(train['geohash'].unique())
test_geo = set(test['geohash'].unique())

print(f"Unique geohashes in train: {len(train_geo)}")
print(f"Unique geohashes in test:  {len(test_geo)}")
print(f"Test geohashes NOT in train at all: {len(test_geo - train_geo)}")
print(f"Test geohashes that ARE in train:   {len(test_geo & train_geo)}")

# Day 48 specifically
train_day48_geo = set(train[train['day'] == 48]['geohash'].unique())
print(f"\nUnique geohashes in train day 48: {len(train_day48_geo)}")
print(f"Test geohashes that ARE in train day 48: {len(test_geo & train_day48_geo)}")
print(f"Test geohashes NOT in train day 48: {len(test_geo - train_day48_geo)}")

# ============================================================
# 7. Timestamp analysis
# ============================================================
print("\n" + "=" * 80)
print("7. TIMESTAMP ANALYSIS")
print("=" * 80)

train_ts = set(train['timestamp'].unique())
test_ts = set(test['timestamp'].unique())

print(f"Unique timestamps in train: {len(train_ts)}")
print(f"Unique timestamps in test:  {len(test_ts)}")
print(f"Train timestamps NOT in test: {len(train_ts - test_ts)}")
print(f"Test timestamps NOT in train: {len(test_ts - train_ts)}")
print(f"Common timestamps: {len(train_ts & test_ts)}")

# Show a few examples
print(f"\nSample train timestamps: {sorted(list(train_ts))[:10]}")
print(f"Sample test timestamps:  {sorted(list(test_ts))[:10]}")

# ============================================================
# 8. Day analysis
# ============================================================
print("\n" + "=" * 80)
print("8. DAY ANALYSIS")
print("=" * 80)

print(f"\nTrain day value counts:")
print(train['day'].value_counts().sort_index().to_string())

print(f"\nTest day value counts:")
print(test['day'].value_counts().sort_index().to_string())

print(f"\nTrain day 48 rows: {len(train[train['day'] == 48])}")
print(f"Train day 49 rows: {len(train[train['day'] == 49])}")
print(f"Test  day 49 rows: {len(test[test['day'] == 49])}")
print(f"Is test ALL day 49? {(test['day'] == 49).all()}")

# ============================================================
# 9. Demand analysis by group
# ============================================================
print("\n" + "=" * 80)
print("9. DEMAND BY GROUP")
print("=" * 80)

print("\n--- Mean demand by RoadType ---")
print(train.groupby('roadtype')['demand'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False).to_string())

print("\n--- Mean demand by Weather ---")
print(train.groupby('weather')['demand'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False).to_string())

print("\n--- Mean demand by hour of day ---")
# Parse timestamp to extract hour
train['hour'] = train['timestamp'].astype(str).str.split(':').str[0].astype(int)
print(train.groupby('hour')['demand'].agg(['mean', 'median', 'count']).to_string())

print("\n--- Mean demand by day (48 vs 49) ---")
print(train.groupby('day')['demand'].agg(['mean', 'median', 'count']).to_string())

# ============================================================
# 10. First 5 rows
# ============================================================
print("\n" + "=" * 80)
print("10. FIRST 5 ROWS")
print("=" * 80)

print("\n--- Train (first 5 rows) ---")
print(train.head().to_string())

print("\n--- Test (first 5 rows) ---")
print(test.head().to_string())

print("\n" + "=" * 80)
print("EDA COMPLETE!")
print("=" * 80)
