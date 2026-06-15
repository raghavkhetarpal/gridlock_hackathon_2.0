import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("STREET REGIME OPTIMIZATION & DIAGNOSTICS")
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

# Align raw variables
train_proc['roadtype_raw'] = train_raw['roadtype']
train_proc['weather_raw'] = train_raw['weather']
train_proc['timestamp_raw'] = train_raw['timestamp']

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
X_hw_tr = hw_train[hw_train['is_day_49'] == 0].drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
y_hw_tr = hw_train[hw_train['is_day_49'] == 0]['demand']
z_hw_tr = hw_target_transform(y_hw_tr)
X_hw_va = hw_train[hw_train['is_day_49'] == 1].drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
y_hw_va = hw_train[hw_train['is_day_49'] == 1]['demand']
z_hw_va = hw_target_transform(y_hw_va)

X_st_tr = st_train[st_train['is_day_49'] == 0].drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
y_st_tr = st_train[st_train['is_day_49'] == 0]['demand']
X_st_va = st_train[st_train['is_day_49'] == 1].drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
y_st_va = st_train[st_train['is_day_49'] == 1]['demand']

X_res_tr = res_train[res_train['is_day_49'] == 0].drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
y_res_tr = res_train[res_train['is_day_49'] == 0]['demand']
X_res_va = res_train[res_train['is_day_49'] == 1].drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
y_res_va = res_train[res_train['is_day_49'] == 1]['demand']

# Train Highway and Residential models (fixed baseline)
cat_hw = CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_hw.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_hw = cat_hw.get_best_iteration()
hw_pred_raw = np.clip(hw_target_inv_transform(cat_hw.predict(X_hw_va)), 0, 1)
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_cal = iso_reg.predict(hw_pred_raw)

cat_res = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=6, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_res.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_res = cat_res.get_best_iteration()
res_pred_va = np.clip(cat_res.predict(X_res_va), 0, 1)

# ============================================================
# STEP 1: Diagnose Street
# ============================================================
print("\n" + "=" * 80)
print("1. STREET REGIME DIAGNOSTICS")
print("=" * 80)

# A) Train current best Street model to extract importances
current_st = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=6, random_seed=52, early_stopping_rounds=100, verbose=False)
current_st.fit(X_st_tr, hw_target_transform(y_st_tr), eval_set=(X_st_va, hw_target_transform(y_st_va)))
best_iter_current_st = current_st.get_best_iteration()

st_imp = pd.Series(current_st.feature_importances_, index=X_st_tr.columns).sort_values(ascending=False)
print("\n--- Current Street CatBoost Top 10 Features ---")
print(st_imp.head(10).to_string())

# B) Distribution of demand for Street rows
print("\n--- Street Demand Distribution (Day 49 Val) ---")
counts, bins = np.histogram(y_st_va, bins=10)
for idx in range(len(counts)):
    print(f"  Bin {idx+1}: [{bins[idx]:.4f} - {bins[idx+1]:.4f}] -> Count: {counts[idx]}")

# C) Mean demand by hour for Street rows
st_val_df = st_train[st_train['is_day_49'] == 1].copy()
st_val_df['hour'] = st_val_df['timestamp_raw'].astype(str).str.split(':').str[0].astype(int)
print("\n--- Mean Demand by Hour (Day 49 Val) ---")
print(st_val_df.groupby('hour')['demand'].agg(['mean', 'count']).to_string())

# D) Mean demand by NumberOfLanes
print("\n--- Mean Demand by NumberOfLanes (Day 49 Val) ---")
print(st_val_df.groupby('numberoflanes')['demand'].agg(['mean', 'count']).to_string())

# E) Mean demand by Weather
print("\n--- Mean Demand by Weather (Day 49 Val) ---")
print(st_val_df.groupby('weather_raw')['demand'].agg(['mean', 'count']).to_string())

# ============================================================
# STEP 2: Evaluate Variations
# ============================================================
print("\n" + "=" * 80)
print("2. STREET MODEL VARIATION TESTING")
print("=" * 80)

# Helper to compute overall R2
def get_overall_r2(st_pred):
    val_preds = pd.Series(index=train_proc[train_proc['is_day_49'] == 1].index)
    val_preds.loc[hw_train[hw_train['is_day_49'] == 1].index] = hw_pred_cal
    val_preds.loc[st_train[st_train['is_day_49'] == 1].index] = st_pred
    val_preds.loc[res_train[res_train['is_day_49'] == 1].index] = res_pred_va
    return r2_score(train_proc[train_proc['is_day_49'] == 1]['demand'], val_preds)

variations_results = {}

# Variation A: XGBoost
print("\n[Variation A] Training XGBoost...")
xgb_model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.01, max_depth=4, subsample=0.7, random_state=52, early_stopping_rounds=100, n_jobs=-1, tree_method='hist')
xgb_model.fit(X_st_tr, y_st_tr, eval_set=[(X_st_va, y_st_va)], verbose=False)
best_iter_a = getattr(xgb_model, 'best_iteration', 2000)
pred_a = np.clip(xgb_model.predict(X_st_va), 0, 1)
r2_a = r2_score(y_st_va, pred_a)
overall_a = get_overall_r2(pred_a)
print(f"  Street R2: {r2_a:.6f} | Overall R2: {overall_a:.6f}")
variations_results['A'] = (r2_a, overall_a, 'xgb', xgb_model, best_iter_a)

# Variation B: CatBoost shallower depth=4
print("\n[Variation B] Training CatBoost (depth=4, raw target)...")
cat_b = CatBoostRegressor(iterations=3000, learning_rate=0.01, depth=4, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_b.fit(X_st_tr, y_st_tr, eval_set=(X_st_va, y_st_va))
best_iter_b = cat_b.get_best_iteration()
pred_b = np.clip(cat_b.predict(X_st_va), 0, 1)
r2_b = r2_score(y_st_va, pred_b)
overall_b = get_overall_r2(pred_b)
print(f"  Street R2: {r2_b:.6f} | Overall R2: {overall_b:.6f}")
variations_results['B'] = (r2_b, overall_b, 'cat_raw', cat_b, best_iter_b)

# Variation C: CatBoost (depth=6, log target)
print("\n[Variation C] Training CatBoost (depth=6, log target - Current)...")
pred_c = np.clip(hw_target_inv_transform(current_st.predict(X_st_va)), 0, 1)
r2_c = r2_score(y_st_va, pred_c)
overall_c = get_overall_r2(pred_c)
print(f"  Street R2: {r2_c:.6f} | Overall R2: {overall_c:.6f}")
variations_results['C'] = (r2_c, overall_c, 'cat_log', current_st, best_iter_current_st)

# Variation D: Average top 2 seeds of CatBoost [42, 52, 72, 314]
print("\n[Variation D] Evaluating Multi-Seed CatBoost...")
seeds = [42, 52, 72, 314]
seed_preds = {}
seed_scores = {}
seed_iters = {}

for s in seeds:
    model_s = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=6, random_seed=s, early_stopping_rounds=100, verbose=False)
    model_s.fit(X_st_tr, hw_target_transform(y_st_tr), eval_set=(X_st_va, hw_target_transform(y_st_va)))
    seed_iters[s] = model_s.get_best_iteration()
    pred_s = np.clip(hw_target_inv_transform(model_s.predict(X_st_va)), 0, 1)
    seed_preds[s] = pred_s
    seed_scores[s] = r2_score(y_st_va, pred_s)
    print(f"  Seed {s:<3d} -> Street R2: {seed_scores[s]:.6f}")

sorted_seeds = sorted(seeds, key=lambda s: seed_scores[s], reverse=True)
top_2_seeds = sorted_seeds[:2]
print(f"  Top 2 Seeds selected: {top_2_seeds}")
pred_d = (seed_preds[top_2_seeds[0]] + seed_preds[top_2_seeds[1]]) / 2.0
r2_d = r2_score(y_st_va, pred_d)
overall_d = get_overall_r2(pred_d)
print(f"  Street R2: {r2_d:.6f} | Overall R2: {overall_d:.6f}")
variations_results['D'] = (r2_d, overall_d, 'seed_avg', top_2_seeds, seed_iters)

# Compare and select best
best_var_name = max(variations_results, key=lambda k: variations_results[k][1])
best_street_r2, best_overall_r2, var_type, model_obj, best_iter_val = variations_results[best_var_name]

print("\n" + "=" * 80)
print(f"Best Variation Found: {best_var_name} with Overall R2 = {best_overall_r2:.6f}")
print("=" * 80)

if best_overall_r2 > 0.875565:
    print(f"\nSAVED, new R²={best_overall_r2:.6f}")
    
    # Retrain Highway
    X_hw_full = hw_train.drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
    z_hw_full = hw_target_transform(hw_train['demand'])
    X_hw_test = test_proc[is_hw_te].copy()
    X_hw_test = X_hw_test.drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_hw_final = CatBoostRegressor(iterations=best_iter_hw, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, verbose=False)
    cat_hw_final.fit(X_hw_full, z_hw_full)
    hw_pred_te_raw = np.clip(hw_target_inv_transform(cat_hw_final.predict(X_hw_test)), 0, 1)
    hw_pred_te = np.clip(iso_reg.predict(hw_pred_te_raw), 0, 1)
    
    # Retrain Residential
    X_res_full = res_train.drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
    y_res_full = res_train['demand']
    X_res_test = test_proc[is_res_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_res_final = CatBoostRegressor(iterations=best_iter_res, learning_rate=0.03, depth=6, random_seed=52, verbose=False)
    cat_res_final.fit(X_res_full, y_res_full)
    res_pred_te = np.clip(cat_res_final.predict(X_res_test), 0, 1)
    
    # Retrain Street depending on variation
    X_st_full = st_train.drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
    y_st_full = st_train['demand']
    X_st_test = test_proc[is_st_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    
    if var_type == 'xgb':
        xgb_final = xgb.XGBRegressor(n_estimators=best_iter_val, learning_rate=0.01, max_depth=4, subsample=0.7, random_state=52, n_jobs=-1, tree_method='hist')
        xgb_final.fit(X_st_full, y_st_full, verbose=False)
        st_pred_te = np.clip(xgb_final.predict(X_st_test), 0, 1)
        
    elif var_type == 'cat_raw':
        cat_final = CatBoostRegressor(iterations=best_iter_val, learning_rate=0.01, depth=4, random_seed=52, verbose=False)
        cat_final.fit(X_st_full, y_st_full)
        st_pred_te = np.clip(cat_final.predict(X_st_test), 0, 1)
        
    elif var_type == 'cat_log':
        cat_final = CatBoostRegressor(iterations=best_iter_val, learning_rate=0.03, depth=6, random_seed=52, verbose=False)
        cat_final.fit(X_st_full, hw_target_transform(y_st_full))
        st_pred_te = np.clip(hw_target_inv_transform(cat_final.predict(X_st_test)), 0, 1)
        
    elif var_type == 'seed_avg':
        st_preds_list = []
        for s in model_obj: # model_obj contains the top 2 seeds
            cat_final_s = CatBoostRegressor(iterations=best_iter_val[s], learning_rate=0.03, depth=6, random_seed=s, verbose=False)
            cat_final_s.fit(X_st_full, hw_target_transform(y_st_full))
            pred_s_te = np.clip(hw_target_inv_transform(cat_final_s.predict(X_st_test)), 0, 1)
            st_preds_list.append(pred_s_te)
        st_pred_te = (st_preds_list[0] + st_preds_list[1]) / 2.0
        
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
