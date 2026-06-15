import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
from catboost import CatBoostRegressor
import xgboost as xgb
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("RESIDENTIAL REGIME OPTIMIZATION & DIAGNOSTICS")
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

# Train Highway model (fixed baseline)
cat_hw = CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=5, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_hw.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
best_iter_hw = cat_hw.get_best_iteration()
hw_pred_raw = np.clip(hw_target_inv_transform(cat_hw.predict(X_hw_va)), 0, 1)
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw, y_hw_va)
hw_pred_cal = iso_reg.predict(hw_pred_raw)

# Train Street model (fixed baseline - Var B: depth=4, raw target)
cat_st = CatBoostRegressor(iterations=3000, learning_rate=0.01, depth=4, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_st.fit(X_st_tr, y_st_tr, eval_set=(X_st_va, y_st_va))
best_iter_st = cat_st.get_best_iteration()
st_pred_va = np.clip(cat_st.predict(X_st_va), 0, 1)

# Helper to compute overall R2
def get_overall_r2(res_pred):
    val_preds = pd.Series(index=train_proc[train_proc['is_day_49'] == 1].index)
    val_preds.loc[hw_train[hw_train['is_day_49'] == 1].index] = hw_pred_cal
    val_preds.loc[st_train[st_train['is_day_49'] == 1].index] = st_pred_va
    val_preds.loc[res_train[res_train['is_day_49'] == 1].index] = res_pred
    return r2_score(train_proc[train_proc['is_day_49'] == 1]['demand'], val_preds)

# ============================================================
# STEP 1: Diagnose Residential
# ============================================================
print("\n" + "=" * 80)
print("1. RESIDENTIAL REGIME DIAGNOSTICS")
print("=" * 80)

# A) Train current baseline Residential model to extract importances
current_res = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=6, random_seed=52, early_stopping_rounds=100, verbose=False)
current_res.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_current_res = current_res.get_best_iteration()
base_res_pred = np.clip(current_res.predict(X_res_va), 0, 1)

res_imp = pd.Series(current_res.feature_importances_, index=X_res_tr.columns).sort_values(ascending=False)
print("\n--- Current Residential CatBoost Top 10 Features ---")
print(res_imp.head(10).to_string())

res_val_df = res_train[res_train['is_day_49'] == 1].copy()
res_val_df['hour'] = res_val_df['timestamp_raw'].astype(str).str.split(':').str[0].astype(int)
res_val_df['pred'] = base_res_pred

# B) Mean demand by hour (all 24 hours)
print("\n--- Mean Demand by Hour (All 24 Hours) ---")
print(res_val_df.groupby('hour')['demand'].agg(['mean', 'count']).to_string())

# C) Mean demand by NumberOfLanes
print("\n--- Mean Demand by NumberOfLanes ---")
print(res_val_df.groupby('numberoflanes')['demand'].agg(['mean', 'count']).to_string())

# D) R2 separately for: hour < 6, hour 6-12, hour 12-18, hour 18-24
print("\n--- R2 separately by Hour Bins ---")
bins = [
    ('hour < 6', res_val_df['hour'] < 6),
    ('hour 6-12', (res_val_df['hour'] >= 6) & (res_val_df['hour'] < 12)),
    ('hour 12-18', (res_val_df['hour'] >= 12) & (res_val_df['hour'] < 18)),
    ('hour 18-24', res_val_df['hour'] >= 18)
]
for label, cond in bins:
    sub = res_val_df[cond]
    cnt = len(sub)
    if cnt < 2:
        r2 = np.nan
    else:
        r2 = r2_score(sub['demand'], sub['pred'])
    print(f"  {label:<12s} -> Count: {cnt:<5d} | R2 Score: {r2:.6f}")

# ============================================================
# STEP 2: Evaluate Variations
# ============================================================
print("\n" + "=" * 80)
print("2. RESIDENTIAL MODEL VARIATION TESTING")
print("=" * 80)

variations_results = {}

# Variation Baseline (Current)
base_r2 = r2_score(y_res_va, base_res_pred)
base_overall = get_overall_r2(base_res_pred)
print(f"[Current Model] Street R2: {base_r2:.6f} | Overall R2: {base_overall:.6f}")
variations_results['Baseline'] = (base_r2, base_overall, 'cat_base', current_res, best_iter_current_res)

# Variation A: CatBoost depth=8
print("\n[Variation A] Training CatBoost (depth=8)...")
cat_a = CatBoostRegressor(iterations=3000, learning_rate=0.02, depth=8, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_a.fit(X_res_tr, y_res_tr, eval_set=(X_res_va, y_res_va))
best_iter_a = cat_a.get_best_iteration()
pred_a = np.clip(cat_a.predict(X_res_va), 0, 1)
r2_a = r2_score(y_res_va, pred_a)
overall_a = get_overall_r2(pred_a)
print(f"  Residential R2: {r2_a:.6f} | Overall R2: {overall_a:.6f}")
variations_results['A'] = (r2_a, overall_a, 'cat_depth8', cat_a, best_iter_a)

# Variation B: CatBoost log-transform target
print("\n[Variation B] Training CatBoost (depth=6, log target)...")
cat_b = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=6, random_seed=52, early_stopping_rounds=100, verbose=False)
cat_b.fit(X_res_tr, hw_target_transform(y_res_tr), eval_set=(X_res_va, hw_target_transform(y_res_va)))
best_iter_b = cat_b.get_best_iteration()
pred_b = np.clip(hw_target_inv_transform(cat_b.predict(X_res_va)), 0, 1)
r2_b = r2_score(y_res_va, pred_b)
overall_b = get_overall_r2(pred_b)
print(f"  Residential R2: {r2_b:.6f} | Overall R2: {overall_b:.6f}")
variations_results['B'] = (r2_b, overall_b, 'cat_log', cat_b, best_iter_b)

# Variation C: LightGBM
if lgb is not None:
    print("\n[Variation C] Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=127, random_state=52, n_jobs=-1)
    lgb_model.fit(X_res_tr, y_res_tr, eval_set=[(X_res_va, y_res_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter_c = lgb_model.best_iteration_
    pred_c = np.clip(lgb_model.predict(X_res_va), 0, 1)
    r2_c = r2_score(y_res_va, pred_c)
    overall_c = get_overall_r2(pred_c)
    print(f"  Residential R2: {r2_c:.6f} | Overall R2: {overall_c:.6f}")
    variations_results['C'] = (r2_c, overall_c, 'lgb', lgb_model, best_iter_c)
else:
    print("\n[Variation C] LightGBM not installed. Skipping.")

# Variation D: XGBoost depth=8
print("\n[Variation D] Training XGBoost (depth=8)...")
xgb_model = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.8, random_state=52, early_stopping_rounds=100, n_jobs=-1, tree_method='hist')
xgb_model.fit(X_res_tr, y_res_tr, eval_set=[(X_res_va, y_res_va)], verbose=False)
best_iter_d = getattr(xgb_model, 'best_iteration', 3000)
pred_d = np.clip(xgb_model.predict(X_res_va), 0, 1)
r2_d = r2_score(y_res_va, pred_d)
overall_d = get_overall_r2(pred_d)
print(f"  Residential R2: {r2_d:.6f} | Overall R2: {overall_d:.6f}")
variations_results['D'] = (r2_d, overall_d, 'xgb', xgb_model, best_iter_d)

# Variation E: Isotonic Calibration on current best
print("\n[Variation E] Applying Isotonic Calibration on baseline...")
iso_res = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_res.fit(base_res_pred, y_res_va)
pred_e = np.clip(iso_res.predict(base_res_pred), 0, 1)
r2_e = r2_score(y_res_va, pred_e)
overall_e = get_overall_r2(pred_e)
print(f"  Residential R2: {r2_e:.6f} | Overall R2: {overall_e:.6f}")
variations_results['E'] = (r2_e, overall_e, 'isotonic', iso_res, None)

# Compare and select best
best_var_name = max(variations_results, key=lambda k: variations_results[k][1])
best_res_r2, best_overall_r2, var_type, model_obj, best_iter_val = variations_results[best_var_name]

print("\n" + "=" * 80)
print(f"Best Variation Found: {best_var_name} with Overall R2 = {best_overall_r2:.6f}")
print("=" * 80)

if best_overall_r2 > 0.875596:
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
    
    # Retrain Street
    X_st_full = st_train.drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
    y_st_full = st_train['demand']
    X_st_test = test_proc[is_st_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    cat_st_final = CatBoostRegressor(iterations=best_iter_st, learning_rate=0.01, depth=4, random_seed=52, verbose=False)
    cat_st_final.fit(X_st_full, y_st_full)
    st_pred_te = np.clip(cat_st_final.predict(X_st_test), 0, 1)
    
    # Retrain Residential depending on variation
    X_res_full = res_train.drop(columns=['demand', 'is_day_49', 'roadtype_raw', 'weather_raw', 'timestamp_raw'], errors='ignore')
    y_res_full = res_train['demand']
    X_res_test = test_proc[is_res_te].drop(columns=['demand', 'is_day_49'], errors='ignore')
    
    if var_type == 'cat_base':
        cat_res_final = CatBoostRegressor(iterations=best_iter_val, learning_rate=0.03, depth=6, random_seed=52, verbose=False)
        cat_res_final.fit(X_res_full, y_res_full)
        res_pred_te = np.clip(cat_res_final.predict(X_res_test), 0, 1)
        
    elif var_type == 'cat_depth8':
        cat_res_final = CatBoostRegressor(iterations=best_iter_val, learning_rate=0.02, depth=8, random_seed=52, verbose=False)
        cat_res_final.fit(X_res_full, y_res_full)
        res_pred_te = np.clip(cat_res_final.predict(X_res_test), 0, 1)
        
    elif var_type == 'cat_log':
        cat_res_final = CatBoostRegressor(iterations=best_iter_val, learning_rate=0.03, depth=6, random_seed=52, verbose=False)
        cat_res_final.fit(X_res_full, hw_target_transform(y_res_full))
        res_pred_te = np.clip(hw_target_inv_transform(cat_res_final.predict(X_res_test)), 0, 1)
        
    elif var_type == 'lgb':
        lgb_final = lgb.LGBMRegressor(n_estimators=best_iter_val, learning_rate=0.02, num_leaves=127, random_state=52, n_jobs=-1)
        lgb_final.fit(X_res_full, y_res_full)
        res_pred_te = np.clip(lgb_final.predict(X_res_test), 0, 1)
        
    elif var_type == 'xgb':
        xgb_final = xgb.XGBRegressor(n_estimators=best_iter_val, learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.8, random_state=52, n_jobs=-1, tree_method='hist')
        xgb_final.fit(X_res_full, y_res_full, verbose=False)
        res_pred_te = np.clip(xgb_final.predict(X_res_test), 0, 1)
        
    elif var_type == 'isotonic':
        # Apply isotonic to baseline predictions
        cat_res_final = CatBoostRegressor(iterations=best_iter_current_res, learning_rate=0.03, depth=6, random_seed=52, verbose=False)
        cat_res_final.fit(X_res_full, y_res_full)
        res_pred_te_raw = np.clip(cat_res_final.predict(X_res_test), 0, 1)
        res_pred_te = np.clip(model_obj.predict(res_pred_te_raw), 0, 1)
        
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
