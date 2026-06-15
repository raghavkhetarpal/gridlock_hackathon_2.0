import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("TEST STREET SEED SWAP")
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

# Pre-train Highway model (seed 52)
print("Training Highway model...")
cat_hw = CatBoostRegressor(
    iterations=1200,
    learning_rate=0.005539856036641262,
    depth=3,
    l2_leaf_reg=1,
    bagging_temperature=0.3640371819460799,
    random_strength=1.9998772773823776,
    min_data_in_leaf=17,
    random_seed=52,
    early_stopping_rounds=100,
    verbose=False
)
cat_hw.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_hw = cat_hw.get_best_iteration()
hw_pred_raw = np.clip(hw_target_inv_transform(cat_hw.predict(X_hw_va)), 0, 1)
iso_hw = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_hw.fit(hw_pred_raw, y_hw_va)
hw_pred_cal = iso_hw.predict(hw_pred_raw)

# Pre-train Residential model (seed 72)
print("Training Residential model with seed 72...")
cat_res = CatBoostRegressor(
    iterations=2000,
    learning_rate=0.08685298097848636,
    depth=10,
    l2_leaf_reg=1,
    bagging_temperature=1.529306579196922,
    random_strength=0.12289286137643882,
    min_data_in_leaf=14,
    random_seed=72,
    early_stopping_rounds=100,
    verbose=False
)
cat_res.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_res = cat_res.get_best_iteration()
res_pred_raw = np.clip(cat_res.predict(X_res_va), 0, 1)
iso_res = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_res.fit(res_pred_raw, y_res_va)
res_pred_cal = iso_res.predict(res_pred_raw)

# Test seeds for Street
seeds = [42, 72, 102, 123, 200, 314]
best_overall_r2 = 0.900755
best_seed = 52
best_st_r2 = 0.103110
best_iter_st = 27
best_st_iso = None

print("\nTesting Street seeds...")
for s in seeds:
    cat_st = CatBoostRegressor(
        iterations=4000,
        learning_rate=0.01628637183359409,
        depth=6,
        l2_leaf_reg=7,
        bagging_temperature=1.5855945659120445,
        random_strength=0.45224050906451285,
        min_data_in_leaf=20,
        random_seed=s,
        early_stopping_rounds=100,
        verbose=False
    )
    cat_st.fit(X_st_tr, y_st_tr, eval_set=(X_st_va, y_st_va))
    best_iter = cat_st.get_best_iteration()
    st_pred_raw = np.clip(cat_st.predict(X_st_va), 0, 1)
    
    iso_st_temp = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    iso_st_temp.fit(st_pred_raw, y_st_va)
    st_pred_cal = iso_st_temp.predict(st_pred_raw)
    
    st_r2 = r2_score(y_st_va, st_pred_cal)
    
    # Combined overall R2
    val_preds = pd.Series(index=train_proc[train_proc['is_day_49'] == 1].index)
    val_preds.loc[hw_train[hw_train['is_day_49'] == 1].index] = hw_pred_cal
    val_preds.loc[st_train[st_train['is_day_49'] == 1].index] = st_pred_cal
    val_preds.loc[res_train[res_train['is_day_49'] == 1].index] = res_pred_cal
    overall_r2 = r2_score(train_proc[train_proc['is_day_49'] == 1]['demand'], val_preds)
    
    print(f"  Seed {s:3d} | Street R²: {st_r2:.6f} | Overall R²: {overall_r2:.6f} (Best Iteration: {best_iter})")
    
    if overall_r2 > best_overall_r2:
        best_overall_r2 = overall_r2
        best_seed = s
        best_st_r2 = st_r2
        best_iter_st = best_iter
        best_st_iso = iso_st_temp

if best_overall_r2 > 0.900755:
    print(f"\nSAVED, new R²={best_overall_r2:.6f}, best seed={best_seed}")
    
    # Retrain Highway (seed 52)
    print("Retraining Highway Model...")
    X_hw_full = hw_train.drop(columns=['demand', 'is_day_49'])
    z_hw_full = hw_target_transform(hw_train['demand'])
    X_hw_test = test_proc[is_hw_te].copy()
    X_hw_test = X_hw_test.drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_hw_final = CatBoostRegressor(
        iterations=best_iter_hw,
        learning_rate=0.005539856036641262,
        depth=3,
        l2_leaf_reg=1,
        bagging_temperature=0.3640371819460799,
        random_strength=1.9998772773823776,
        min_data_in_leaf=17,
        random_seed=52,
        verbose=False
    )
    cat_hw_final.fit(X_hw_full, z_hw_full)
    hw_pred_te_raw = np.clip(hw_target_inv_transform(cat_hw_final.predict(X_hw_test)), 0, 1)
    hw_pred_te = np.clip(iso_hw.predict(hw_pred_te_raw), 0, 1)
    
    # Retrain Street
    print(f"Retraining Street Model with best seed {best_seed}...")
    X_st_full = st_train.drop(columns=['demand', 'is_day_49'])
    y_st_full = st_train['demand']
    X_st_test = test_proc[is_st_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_st_final = CatBoostRegressor(
        iterations=best_iter_st,
        learning_rate=0.01628637183359409,
        depth=6,
        l2_leaf_reg=7,
        bagging_temperature=1.5855945659120445,
        random_strength=0.45224050906451285,
        min_data_in_leaf=20,
        random_seed=best_seed,
        verbose=False
    )
    cat_st_final.fit(X_st_full, y_st_full)
    st_pred_te_raw = np.clip(cat_st_final.predict(X_st_test), 0, 1)
    st_pred_te = np.clip(best_st_iso.predict(st_pred_te_raw), 0, 1)
    
    # Retrain Residential (seed 72)
    print("Retraining Residential Model with seed 72...")
    X_res_full = res_train.drop(columns=['demand', 'is_day_49'])
    y_res_full = res_train['demand']
    X_res_test = test_proc[is_res_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    
    cat_res_final = CatBoostRegressor(
        iterations=best_iter_res,
        learning_rate=0.08685298097848636,
        depth=10,
        l2_leaf_reg=1,
        bagging_temperature=1.529306579196922,
        random_strength=0.12289286137643882,
        min_data_in_leaf=14,
        random_seed=72,
        verbose=False
    )
    cat_res_final.fit(X_res_full, y_res_full)
    res_pred_te_raw = np.clip(cat_res_final.predict(X_res_test), 0, 1)
    res_pred_te = np.clip(iso_res.predict(res_pred_te_raw), 0, 1)
    
    # Combine predictions
    test_preds_combined = np.zeros(len(test_orig))
    test_orig_idx = test_proc.index
    idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}
    
    for i, idx in enumerate(test_proc[is_hw_te].index):
        test_preds_combined[idx_map_te[idx]] = hw_pred_te[i]
    for i, idx in enumerate(test_proc[is_st_te].index):
        test_preds_combined[idx_map_te[idx]] = st_pred_te[i]
    for i, idx in enumerate(test_proc[is_res_te].index):
        test_preds_combined[idx_map_te[idx]] = res_pred_te[i]
        
    submission = pd.DataFrame({
        'Index': test_orig['Index'],
        'demand': test_preds_combined
    })
    
    assert submission.shape == (41778, 2)
    assert list(submission.columns) == ["Index", "demand"]
    assert submission["Index"].equals(test_orig["Index"])
    
    submission.to_csv(r'd:\gridathon\submission_blended_final.csv', index=False)
    print("  Saved submission_blended_final.csv")
else:
    print("\nNO CHANGE — seed 52 remains best for Street")
