import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("GLOBAL ISOTONIC CALIBRATION TEST")
print("=" * 80)

# [1] Load Data
print("\n[1] Loading data...")
train_raw = pd.read_csv(r'd:\gridathon\dataset\train.csv')
train_raw.columns = train_raw.columns.str.strip().str.lower().str.replace(' ', '_')

test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

bad_feats = [
    'demand_lag_day48', 'geohash_time_mean_demand', 'geohash_hour_mean', 
    'geohash_mean_demand', 'roadtype_hour_mean', 'geohash_numberoflanes_mean',
    'geo_timestamp_mean', 'geo_timestamp_std', 'roadtype_timestamp_mean', 'timestamp_mean',
    'geo_l5_hour_mean', 'hour_mean', 'geo_hour_count', 'geo_l5_hour_count'
]
train_proc = train_proc.drop(columns=[c for c in bad_feats if c in train_proc.columns])
test_proc = test_proc.drop(columns=[c for c in bad_feats if c in test_proc.columns])

is_hw_tr = train_proc['roadtype_Highway'] == 1
is_st_tr = train_proc['roadtype_Street'] == 1
is_res_tr = train_proc['roadtype_Residential'] == 1

is_hw_te = test_proc['roadtype_Highway'] == 1
is_st_te = test_proc['roadtype_Street'] == 1
is_res_te = test_proc['roadtype_Residential'] == 1

# Split datasets
hw_train = train_proc[is_hw_tr].copy()
st_train = train_proc[is_st_tr].copy()
res_train = train_proc[is_res_tr].copy()

# Add interaction features for Highway only
for df in [hw_train, test_proc]:
    df['lanes_x_large'] = df['numberoflanes'] * df['largevehicles_allowed']
    df['lat_x_lon'] = df['latitude'] * df['longitude']
    df['highway_x_max'] = df['roadtype_Highway'] * df['is_max_demand']

# Highway transforms
def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

# Split train/val by day 49
X_hw_tr = hw_train[hw_train['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_hw_tr = hw_train[hw_train['is_day_49'] == 0]['demand']
z_hw_tr = hw_target_transform(y_hw_tr)
X_hw_va = hw_train[hw_train['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_hw_va = hw_train[hw_train['is_day_49'] == 1]['demand']
z_hw_va = hw_target_transform(y_hw_va)

X_st_tr = st_train[st_train['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_st_tr = st_train[st_train['is_day_49'] == 0]['demand']
X_st_va = st_train[st_train['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_st_va = st_train[st_train['is_day_49'] == 1]['demand']

X_res_tr = res_train[res_train['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_res_tr = res_train[res_train['is_day_49'] == 0]['demand']
X_res_va = res_train[res_train['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_res_va = res_train[res_train['is_day_49'] == 1]['demand']

# STEP 1 - Train Highway model and get validation raw predictions
print("Training Highway model...")
cat_hw = CatBoostRegressor(
    iterations=1800,
    learning_rate=0.008578,
    depth=5,
    l2_leaf_reg=1,
    bagging_temperature=0.108,
    random_seed=52,
    early_stopping_rounds=100,
    verbose=False
)
cat_hw.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_hw = cat_hw.get_best_iteration()
hw_pred_raw = np.clip(hw_target_inv_transform(cat_hw.predict(X_hw_va)), 0, 1)

# Train Street model and get validation raw predictions
print("Training Street model...")
cat_st = CatBoostRegressor(
    iterations=1900,
    learning_rate=0.007646,
    depth=4,
    l2_leaf_reg=9,
    bagging_temperature=0.387,
    random_seed=52,
    early_stopping_rounds=100,
    verbose=False
)
cat_st.fit(X_st_tr, y_st_tr, eval_set=(X_st_va, y_st_va))
best_iter_st = cat_st.get_best_iteration()
st_pred_raw = np.clip(cat_st.predict(X_st_va), 0, 1)

# Train Residential model and get validation raw predictions
print("Training Residential model...")
cat_res = CatBoostRegressor(
    iterations=2300,
    learning_rate=0.08570,
    depth=8,
    l2_leaf_reg=8,
    bagging_temperature=0.141,
    random_seed=52,
    early_stopping_rounds=100,
    verbose=False
)
cat_res.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_res = cat_res.get_best_iteration()
res_pred_raw = np.clip(cat_res.predict(X_res_va), 0, 1)

# Collect all validation raw predictions and actual target values
val_indices = train_proc[train_proc['is_day_49'] == 1].index

# Align predictions to original validation indices
val_raw_preds = pd.Series(index=val_indices)
val_raw_preds.loc[hw_train[hw_train['is_day_49'] == 1].index] = hw_pred_raw
val_raw_preds.loc[st_train[st_train['is_day_49'] == 1].index] = st_pred_raw
val_raw_preds.loc[res_train[res_train['is_day_49'] == 1].index] = res_pred_raw

val_actual = train_proc[train_proc['is_day_49'] == 1]['demand']

# STEP 2 - Fit ONE global IsotonicRegression on all validation rows combined
print("Fitting single global Isotonic Regression...")
iso_global = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_global.fit(val_raw_preds, val_actual)
val_preds_cal = iso_global.predict(val_raw_preds)

# STEP 4 - Print overall R²
overall_r2 = r2_score(val_actual, val_preds_cal)
print(f"\nOverall validation R² with Global Isotonic: {overall_r2:.6f} vs current 0.898842")

if overall_r2 > 0.898842:
    print(f"\nSAVED, new R²={overall_r2:.6f}")
    
    # Retrain Highway on full data
    print("Retraining Highway Model...")
    X_hw_full = hw_train.drop(columns=['demand', 'is_day_49'])
    z_hw_full = hw_target_transform(hw_train['demand'])
    X_hw_test = test_proc[is_hw_te].copy()
    X_hw_test = X_hw_test.drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_hw_final = CatBoostRegressor(
        iterations=best_iter_hw,
        learning_rate=0.008578,
        depth=5,
        l2_leaf_reg=1,
        bagging_temperature=0.108,
        random_seed=52,
        verbose=False
    )
    cat_hw_final.fit(X_hw_full, z_hw_full)
    hw_pred_te_raw = np.clip(hw_target_inv_transform(cat_hw_final.predict(X_hw_test)), 0, 1)
    
    # Retrain Street on full data
    print("Retraining Street Model...")
    X_st_full = st_train.drop(columns=['demand', 'is_day_49'])
    y_st_full = st_train['demand']
    X_st_test = test_proc[is_st_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_st_final = CatBoostRegressor(
        iterations=best_iter_st,
        learning_rate=0.007646,
        depth=4,
        l2_leaf_reg=9,
        bagging_temperature=0.387,
        random_seed=52,
        verbose=False
    )
    cat_st_final.fit(X_st_full, y_st_full)
    st_pred_te_raw = np.clip(cat_st_final.predict(X_st_test), 0, 1)
    
    # Retrain Residential on full data
    print("Retraining Residential Model...")
    X_res_full = res_train.drop(columns=['demand', 'is_day_49'])
    y_res_full = res_train['demand']
    X_res_test = test_proc[is_res_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_res_final = CatBoostRegressor(
        iterations=best_iter_res,
        learning_rate=0.08570,
        depth=8,
        l2_leaf_reg=8,
        bagging_temperature=0.141,
        random_seed=52,
        verbose=False
    )
    cat_res_final.fit(X_res_full, y_res_full)
    res_pred_te_raw = np.clip(cat_res_final.predict(X_res_test), 0, 1)
    
    # Combine predictions before global isotonic
    test_preds_raw_combined = np.zeros(len(test_orig))
    test_orig_idx = test_proc.index
    idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}
    
    for i, idx in enumerate(test_proc[is_hw_te].index):
        test_preds_raw_combined[idx_map_te[idx]] = hw_pred_te_raw[i]
    for i, idx in enumerate(test_proc[is_st_te].index):
        test_preds_raw_combined[idx_map_te[idx]] = st_pred_te_raw[i]
    for i, idx in enumerate(test_proc[is_res_te].index):
        test_preds_raw_combined[idx_map_te[idx]] = res_pred_te_raw[i]
        
    # Apply global isotonic
    test_preds_cal_combined = np.clip(iso_global.predict(test_preds_raw_combined), 0, 1)
    
    submission = pd.DataFrame({
        'Index': test_orig['Index'],
        'demand': test_preds_cal_combined
    })
    
    assert submission.shape == (41778, 2)
    assert list(submission.columns) == ["Index", "demand"]
    assert submission["Index"].equals(test_orig["Index"])
    
    submission.to_csv(r'd:\gridathon\submission_blended_final.csv', index=False)
    print("  Saved submission_blended_final.csv")
else:
    print("\nNO CHANGE — keeping per-regime isotonic")
