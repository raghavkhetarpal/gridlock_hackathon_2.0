import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("RETUNE RESIDENTIAL MODEL WITH ISOTONIC CALIBRATION")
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

# Train Highway model (fixed baseline)
cat_hw = CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_hw.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_hw = cat_hw.get_best_iteration()
hw_pred_raw = np.clip(hw_target_inv_transform(cat_hw.predict(X_hw_va)), 0, 1)
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_cal = iso_reg.predict(hw_pred_raw)

# Train Street model (fixed baseline with isotonic)
cat_st = CatBoostRegressor(iterations=3000, learning_rate=0.01, depth=4, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_st.fit(X_st_tr, y_st_tr, eval_set=(X_st_va, y_st_va))
best_iter_st = cat_st.get_best_iteration()
st_pred_raw = np.clip(cat_st.predict(X_st_va), 0, 1)
iso_st = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_st.fit(st_pred_raw, y_st_va)
st_pred_cal = iso_st.predict(st_pred_raw)

# Helper to compute overall R2
def get_overall_r2(res_pred):
    val_preds = pd.Series(index=train_proc[train_proc['is_day_49'] == 1].index)
    val_preds.loc[hw_train[hw_train['is_day_49'] == 1].index] = hw_pred_cal
    val_preds.loc[st_train[st_train['is_day_49'] == 1].index] = st_pred_cal
    val_preds.loc[res_train[res_train['is_day_49'] == 1].index] = res_pred
    return r2_score(train_proc[train_proc['is_day_49'] == 1]['demand'], val_preds)

variations_results = {}

# We will test:
# Variation A: depth=4, iterations=3000, learning_rate=0.02, seed=52
# Variation B: depth=6, iterations=3000, learning_rate=0.02, seed=52
# Variation C: depth=6, iterations=2000, learning_rate=0.03, seeds=[52,72,314] averaged
# Variation D: depth=8, iterations=2000, learning_rate=0.02, seed=52

# A
print("\n[Variation A] Training depth=4...")
cat_a = CatBoostRegressor(iterations=3000, learning_rate=0.02, depth=4, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_a.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_a = cat_a.get_best_iteration()
raw_a = np.clip(cat_a.predict(X_res_va), 0, 1)
iso_a = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_a.fit(raw_a, y_res_va)
pred_a = np.clip(iso_a.predict(raw_a), 0, 1)
r2_a = r2_score(y_res_va, pred_a)
overall_a = get_overall_r2(pred_a)
print(f"  Residential R2: {r2_a:.6f} | Overall R2: {overall_a:.6f}")
variations_results['A'] = (r2_a, overall_a, 'single', cat_a, best_iter_a, iso_a, {'depth': 4, 'iterations': 3000, 'learning_rate': 0.02})

# B
print("\n[Variation B] Training depth=6...")
cat_b = CatBoostRegressor(iterations=3000, learning_rate=0.02, depth=6, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_b.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_b = cat_b.get_best_iteration()
raw_b = np.clip(cat_b.predict(X_res_va), 0, 1)
iso_b = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_b.fit(raw_b, y_res_va)
pred_b = np.clip(iso_b.predict(raw_b), 0, 1)
r2_b = r2_score(y_res_va, pred_b)
overall_b = get_overall_r2(pred_b)
print(f"  Residential R2: {r2_b:.6f} | Overall R2: {overall_b:.6f}")
variations_results['B'] = (r2_b, overall_b, 'single', cat_b, best_iter_b, iso_b, {'depth': 6, 'iterations': 3000, 'learning_rate': 0.02})

# C
print("\n[Variation C] Training depth=6 with seed averaging...")
c_seeds = [52, 72, 314]
c_preds = []
c_best_iters = {}
c_models = {}
for s in c_seeds:
    cat_s = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=6, random_seed=s, early_stopping_rounds=100, verbose=False)
    cat_s.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
    c_best_iters[s] = cat_s.get_best_iteration()
    c_models[s] = cat_s
    c_preds.append(np.clip(cat_s.predict(X_res_va), 0, 1))

raw_c = np.mean(c_preds, axis=0)
iso_c = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_c.fit(raw_c, y_res_va)
pred_c = np.clip(iso_c.predict(raw_c), 0, 1)
r2_c = r2_score(y_res_va, pred_c)
overall_c = get_overall_r2(pred_c)
print(f"  Residential R2: {r2_c:.6f} | Overall R2: {overall_c:.6f}")
variations_results['C'] = (r2_c, overall_c, 'multi', c_models, c_best_iters, iso_c, {'depth': 6, 'iterations': 2000, 'learning_rate': 0.03})

# D
print("\n[Variation D] Training depth=8...")
cat_d = CatBoostRegressor(iterations=2000, learning_rate=0.02, depth=8, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_d.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_d = cat_d.get_best_iteration()
raw_d = np.clip(cat_d.predict(X_res_va), 0, 1)
iso_d = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_d.fit(raw_d, y_res_va)
pred_d = np.clip(iso_d.predict(raw_d), 0, 1)
r2_d = r2_score(y_res_va, pred_d)
overall_d = get_overall_r2(pred_d)
print(f"  Residential R2: {r2_d:.6f} | Overall R2: {overall_d:.6f}")
variations_results['D'] = (r2_d, overall_d, 'single', cat_d, best_iter_d, iso_d, {'depth': 8, 'iterations': 2000, 'learning_rate': 0.02})

# Compare and select best
best_var_name = max(variations_results, key=lambda k: variations_results[k][1])
best_res_r2, best_overall_r2, model_mode, model_obj, best_iter_val, best_iso_obj, config_dict = variations_results[best_var_name]

print("\n" + "=" * 80)
print(f"Best Variation Found: {best_var_name} with Overall R2 = {best_overall_r2:.6f}")
print("=" * 80)

# Check vs 0.892570
if best_overall_r2 > 0.892570:
    print(f"\nSAVED, new R²={best_overall_r2:.6f}")
    
    # Retrain Highway
    print("Retraining Highway Model...")
    X_hw_full = hw_train.drop(columns=['demand', 'is_day_49'])
    z_hw_full = hw_target_transform(hw_train['demand'])
    X_hw_test = test_proc[is_hw_te].copy()
    X_hw_test = X_hw_test.drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_hw_final = CatBoostRegressor(iterations=best_iter_hw, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, verbose=False)
    cat_hw_final.fit(X_hw_full, z_hw_full)
    hw_pred_te_raw = np.clip(hw_target_inv_transform(cat_hw_final.predict(X_hw_test)), 0, 1)
    hw_pred_te = np.clip(iso_reg.predict(hw_pred_te_raw), 0, 1)
    
    # Retrain Street
    print("Retraining Street Model...")
    X_st_full = st_train.drop(columns=['demand', 'is_day_49'])
    y_st_full = st_train['demand']
    X_st_test = test_proc[is_st_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_st_final = CatBoostRegressor(iterations=best_iter_st, learning_rate=0.01, depth=4, random_seed=52, verbose=False)
    cat_st_final.fit(X_st_full, y_st_full)
    st_pred_te_raw = np.clip(cat_st_final.predict(X_st_test), 0, 1)
    st_pred_te = np.clip(iso_st.predict(st_pred_te_raw), 0, 1)
    
    # Retrain Residential depending on best variation
    print("Retraining Residential Model...")
    X_res_full = res_train.drop(columns=['demand', 'is_day_49'])
    y_res_full = res_train['demand']
    X_res_test = test_proc[is_res_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    
    if model_mode == 'single':
        cat_res_final = CatBoostRegressor(iterations=best_iter_val, learning_rate=config_dict['learning_rate'], depth=config_dict['depth'], random_seed=52, verbose=False)
        cat_res_final.fit(X_res_full, y_res_full)
        res_pred_te_raw = np.clip(cat_res_final.predict(X_res_test), 0, 1)
        res_pred_te = np.clip(best_iso_obj.predict(res_pred_te_raw), 0, 1)
        
    elif model_mode == 'multi':
        res_preds_list = []
        for s in model_obj.keys():
            cat_final_s = CatBoostRegressor(iterations=best_iter_val[s], learning_rate=config_dict['learning_rate'], depth=config_dict['depth'], random_seed=s, verbose=False)
            cat_final_s.fit(X_res_full, y_res_full)
            pred_s_te = np.clip(cat_final_s.predict(X_res_test), 0, 1)
            res_preds_list.append(pred_s_te)
        res_pred_te_raw = np.mean(res_preds_list, axis=0)
        res_pred_te = np.clip(best_iso_obj.predict(res_pred_te_raw), 0, 1)
        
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
