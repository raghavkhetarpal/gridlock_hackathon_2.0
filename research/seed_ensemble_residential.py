import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("RESIDENTIAL SEED ENSEMBLE TEST")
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

# Pre-train and cache Highway predictions
print("Pre-training Highway model...")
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

# Pre-train and cache Street predictions
print("Pre-training Street model...")
cat_st = CatBoostRegressor(
    iterations=4000,
    learning_rate=0.01628637183359409,
    depth=6,
    l2_leaf_reg=7,
    bagging_temperature=1.5855945659120445,
    random_strength=0.45224050906451285,
    min_data_in_leaf=20,
    random_seed=52,
    early_stopping_rounds=100,
    verbose=False
)
cat_st.fit(X_st_tr, y_st_tr, eval_set=(X_st_va, y_st_va))
best_iter_st = cat_st.get_best_iteration()
st_pred_raw = np.clip(cat_st.predict(X_st_va), 0, 1)
iso_st = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_st.fit(st_pred_raw, y_st_va)
st_pred_cal = iso_st.predict(st_pred_raw)

# STEP 1 - Train Residential CatBoost with seeds: [42, 52, 72, 102, 123, 200, 314]
seeds = [42, 52, 72, 102, 123, 200, 314]
seed_results = {}

for s in seeds:
    print(f"\nTraining Residential seed {s}...")
    cat_res = CatBoostRegressor(
        iterations=2000,
        learning_rate=0.08685298097848636,
        depth=10,
        l2_leaf_reg=1,
        bagging_temperature=1.529306579196922,
        random_strength=0.12289286137643882,
        min_data_in_leaf=14,
        random_seed=s,
        early_stopping_rounds=100,
        verbose=False
    )
    cat_res.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
    best_iter = cat_res.get_best_iteration()
    pred_raw = np.clip(cat_res.predict(X_res_va), 0, 1)
    
    # Fit individual isotonic
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    iso.fit(pred_raw, y_res_va)
    pred_cal = iso.predict(pred_raw)
    r2 = r2_score(y_res_va, pred_cal)
    
    seed_results[s] = {
        'best_iteration': best_iter,
        'pred_raw': pred_raw,
        'r2': r2
    }
    print(f"  Seed {s} validation R² (with isotonic): {r2:.6f} (Best Iteration: {best_iter})")

# STEP 2 - Identify TOP 3 seeds by Residential R²
sorted_seeds = sorted(seed_results.items(), key=lambda x: x[1]['r2'], reverse=True)
top_3 = sorted_seeds[:3]
print("\nTOP 3 Seeds found:")
for rank, (s, res) in enumerate(top_3):
    print(f"  {rank+1}. Seed {s} with R² = {res['r2']:.6f}")

# STEP 3 - Average raw predictions of TOP 3 seeds for Residential,
# then apply Residential isotonic calibration on the averaged predictions
top_3_seeds = [item[0] for item in top_3]
top_3_raw_preds_list = [seed_results[s]['pred_raw'] for s in top_3_seeds]
avg_raw_pred = np.mean(top_3_raw_preds_list, axis=0)

iso_res_ensemble = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_res_ensemble.fit(avg_raw_pred, y_res_va)
res_pred_cal = iso_res_ensemble.predict(avg_raw_pred)

# STEP 4 - Print Residential R² with seed ensemble and Overall R²
res_ensemble_r2 = r2_score(y_res_va, res_pred_cal)
print(f"\nResidential validation R² with seed ensemble: {res_ensemble_r2:.6f}")

def get_overall_r2(res_pred):
    val_preds = pd.Series(index=train_proc[train_proc['is_day_49'] == 1].index)
    val_preds.loc[hw_train[hw_train['is_day_49'] == 1].index] = hw_pred_cal
    val_preds.loc[st_train[st_train['is_day_49'] == 1].index] = st_pred_cal
    val_preds.loc[res_train[res_train['is_day_49'] == 1].index] = res_pred
    return r2_score(train_proc[train_proc['is_day_49'] == 1]['demand'], val_preds)

overall_r2 = get_overall_r2(res_pred_cal)
print(f"Overall validation R²: {overall_r2:.6f} vs current 0.900677")

# STEP 5 - Save if better
if overall_r2 > 0.900677:
    print(f"\nSAVED, new R²={overall_r2:.6f}")
    
    # Retrain Highway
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
    print("Retraining Street Model...")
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
        random_seed=52,
        verbose=False
    )
    cat_st_final.fit(X_st_full, y_st_full)
    st_pred_te_raw = np.clip(cat_st_final.predict(X_st_test), 0, 1)
    st_pred_te = np.clip(iso_st.predict(st_pred_te_raw), 0, 1)
    
    # Retrain Residential (top 3 seeds)
    print("Retraining Residential Models (top 3 seeds)...")
    X_res_full = res_train.drop(columns=['demand', 'is_day_49'])
    y_res_full = res_train['demand']
    X_res_test = test_proc[is_res_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    
    res_te_preds_list = []
    for s in top_3_seeds:
        print(f"  Training Residential on full data with seed {s} (iterations: {seed_results[s]['best_iteration']})...")
        cat_res_final = CatBoostRegressor(
            iterations=seed_results[s]['best_iteration'],
            learning_rate=0.08685298097848636,
            depth=10,
            l2_leaf_reg=1,
            bagging_temperature=1.529306579196922,
            random_strength=0.12289286137643882,
            min_data_in_leaf=14,
            random_seed=s,
            verbose=False
        )
        cat_res_final.fit(X_res_full, y_res_full)
        res_te_preds_list.append(np.clip(cat_res_final.predict(X_res_test), 0, 1))
        
    avg_res_te_raw = np.mean(res_te_preds_list, axis=0)
    res_pred_te = np.clip(iso_res_ensemble.predict(avg_res_te_raw), 0, 1)
    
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
    print("\nNO CHANGE")
