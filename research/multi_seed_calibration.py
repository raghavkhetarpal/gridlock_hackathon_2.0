import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("MULTI-SEED HIGHWAY CALIBRATION PIPELINE")
print("=" * 80)

# [1] Load Data
print("\n[1] Loading stable processed data...")
train_orig = pd.read_csv(r'd:\gridathon\dataset\train.csv')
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

is_day_49_tr = train_proc['is_day_49'] == 1
is_day_48_tr = train_proc['is_day_49'] == 0

is_hw_tr = train_proc['roadtype_Highway'] == 1
is_hw_te = test_proc['roadtype_Highway'] == 1

hw_train_proc = train_proc[is_hw_tr].copy()
nh_train_proc = train_proc[~is_hw_tr].copy()

hw_test_proc = test_proc[is_hw_te].copy()
nh_test_proc = test_proc[~is_hw_te].copy()

for df in [hw_train_proc, hw_test_proc]:
    df['lanes_x_large'] = df['numberoflanes'] * df['largevehicles_allowed']
    df['lat_x_lon'] = df['latitude'] * df['longitude']
    df['highway_x_max'] = df['roadtype_Highway'] * df['is_max_demand']

def hw_target_transform(y): return np.log1p(y * 5)
def hw_target_inv_transform(z): return (np.expm1(z) / 5)

y_hw = hw_train_proc['demand']
z_hw = hw_target_transform(y_hw)

X_hw_tr = hw_train_proc[hw_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
z_hw_tr = z_hw[hw_train_proc['is_day_49'] == 0]
y_hw_tr = y_hw[hw_train_proc['is_day_49'] == 0]

X_hw_va = hw_train_proc[hw_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
z_hw_va = z_hw[hw_train_proc['is_day_49'] == 1]
y_hw_va = y_hw[hw_train_proc['is_day_49'] == 1]

# List of seeds to evaluate
seeds = [42, 52, 62, 72, 82, 92, 102, 123, 156, 200, 314, 999]
seed_results = []
val_preds_by_seed = {}

cat_base_params = {
    'iterations': 3000, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 5,
    'early_stopping_rounds': 100, 'verbose': False
}

print("\n[2] Evaluating Seeds on Highway Validation...")
for s in seeds:
    params = cat_base_params.copy()
    params['random_seed'] = s
    model = CatBoostRegressor(**params)
    model.fit(X_hw_tr, z_hw_tr, eval_set=(X_hw_va, z_hw_va))
    
    # Validation predictions
    z_va = model.predict(X_hw_va)
    pred_va = np.clip(hw_target_inv_transform(z_va), 0, 1)
    val_preds_by_seed[s] = pred_va
    
    r2_hw = r2_score(y_hw_va, pred_va)
    seed_results.append((s, r2_hw, model.get_best_iteration()))
    print(f"  Seed {s:<3d} -> Highway R2: {r2_hw:.6f} (Best Iter: {model.get_best_iteration()})")

# Print sorted table of seed results
seed_results_df = pd.DataFrame(seed_results, columns=['Seed', 'Highway_R2', 'Best_Iteration'])
seed_results_df = seed_results_df.sort_values(by='Highway_R2', ascending=False).reset_index(drop=True)

print("\nSorted Seed Results Table:")
print("-" * 45)
print(f"{'Rank':<5s} | {'Seed':<5s} | {'Highway R2':<12s} | {'Best Iter':<10s}")
print("-" * 45)
for idx, row in seed_results_df.iterrows():
    print(f"{idx+1:<5d} | {int(row['Seed']):<5d} | {row['Highway_R2']:.6f}     | {int(row['Best_Iteration'])}")
print("-" * 45)

top_3_seeds = seed_results_df.head(3)['Seed'].astype(int).tolist()
print(f"Top 3 Seeds: {top_3_seeds}")

# Average validation predictions of top 3 seeds
hw_pred_raw_avg = np.mean([val_preds_by_seed[s] for s in top_3_seeds], axis=0)

# Fit Calibration
iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(hw_pred_raw_avg, y_hw_va)
hw_pred_iso = iso_reg.predict(hw_pred_raw_avg)

# Regularized Isotonic
q_nodes = np.linspace(0, 1, 6)
x_nodes = np.percentile(hw_pred_raw_avg, q_nodes * 100)
x_nodes = np.unique(x_nodes)
y_nodes = iso_reg.predict(x_nodes)
hw_pred_reg = np.interp(hw_pred_raw_avg, x_nodes, y_nodes)

# Apply Blend
best_alpha = 0.80
blend_hw = best_alpha * hw_pred_iso + (1 - best_alpha) * hw_pred_reg

# Non-Highway Model for combined R2
print("\n[3] Training Non-Highway Model...")
y_nh = nh_train_proc['demand']
X_nh_tr = nh_train_proc[nh_train_proc['is_day_49'] == 0].drop(columns=['demand', 'is_day_49'])
y_nh_tr = y_nh[nh_train_proc['is_day_49'] == 0]

X_nh_va = nh_train_proc[nh_train_proc['is_day_49'] == 1].drop(columns=['demand', 'is_day_49'])
y_nh_va = y_nh[nh_train_proc['is_day_49'] == 1]

nh_xgb_params = {
    'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6, 'subsample': 0.8,
    'colsample_bytree': 0.8, 'min_child_weight': 5, 'gamma': 0.1, 'reg_alpha': 0.1,
    'reg_lambda': 1.0, 'random_state': 42, 'n_jobs': -1, 'tree_method': 'hist',
    'early_stopping_rounds': 50
}
nh_xgb = xgb.XGBRegressor(**nh_xgb_params)
nh_xgb.fit(X_nh_tr, y_nh_tr, eval_set=[(X_nh_va, y_nh_va)], verbose=False)
nh_xgb_best = getattr(nh_xgb, 'best_iteration', 1000)
nh_pred_va = np.clip(nh_xgb.predict(X_nh_va), 0, 1)

# Combined validation R2
y_comb = np.concatenate([y_hw_va.values, y_nh_va.values])
p_comb = np.concatenate([blend_hw, nh_pred_va])
new_comb_r2 = r2_score(y_comb, p_comb)

print(f"\n[4] Results Reconstruction:")
print(f"  New Blended Combined R2: {new_comb_r2:.6f}")
print(f"  Comparison vs previous 0.874413: {new_comb_r2 - 0.874413:+.6f}")

# Retrain top 3 seeds on full dataset to generate test predictions
print("\n[5] Retraining Top 3 seeds on FULL dataset...")
X_hw_full = hw_train_proc.drop(columns=['demand', 'is_day_49'])
z_hw_full = hw_target_transform(hw_train_proc['demand'])
X_hw_test = hw_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

full_test_preds = []
for s in top_3_seeds:
    best_iter = int(seed_results_df[seed_results_df['Seed'] == s]['Best_Iteration'].iloc[0])
    params = cat_base_params.copy()
    params['iterations'] = best_iter
    params['random_seed'] = s
    params.pop('early_stopping_rounds', None)
    
    model = CatBoostRegressor(**params)
    model.fit(X_hw_full, z_hw_full, verbose=False)
    z_te = model.predict(X_hw_test)
    pred_te = hw_target_inv_transform(z_te)
    full_test_preds.append(pred_te)

hw_pred_te_raw_avg = np.mean(full_test_preds, axis=0)

# Apply calibrations to averaged test predictions
hw_te_iso = iso_reg.predict(hw_pred_te_raw_avg)
hw_te_reg = np.interp(hw_pred_te_raw_avg, x_nodes, y_nodes)
hw_test_cal = np.clip(best_alpha * hw_te_iso + (1 - best_alpha) * hw_te_reg, 0, 1)

# Non-Highway Retrain
X_nh_full = nh_train_proc.drop(columns=['demand', 'is_day_49'])
y_nh_full = nh_train_proc['demand']
X_nh_test = nh_test_proc.drop(columns=['demand', 'is_day_49'], errors='ignore')

nh_xgb_final_params = nh_xgb_params.copy()
nh_xgb_final_params['n_estimators'] = nh_xgb_best
nh_xgb_final_params.pop('early_stopping_rounds', None)
nh_xgb_final = xgb.XGBRegressor(**nh_xgb_final_params)
nh_xgb_final.fit(X_nh_full, y_nh_full, verbose=False)
nh_test_pred = np.clip(nh_xgb_final.predict(X_nh_test), 0, 1)

test_preds_combined = np.zeros(len(test_orig))
test_orig_idx = test_proc.index
hw_test_indices = hw_test_proc.index
nh_test_indices = nh_test_proc.index
idx_map_te = {idx: i for i, idx in enumerate(test_orig_idx)}

for i, idx in enumerate(hw_test_indices):
    test_preds_combined[idx_map_te[idx]] = hw_test_cal[i]
for i, idx in enumerate(nh_test_indices):
    test_preds_combined[idx_map_te[idx]] = nh_test_pred[i]

submission = pd.DataFrame({
    'Index': test_orig['Index'],
    'demand': test_preds_combined
})

assert submission.shape == (41778, 2)
assert list(submission.columns) == ["Index", "demand"]
assert submission["Index"].equals(test_orig["Index"])

submission.to_csv(r'd:\gridathon\submission_blended_final.csv', index=False)
print("  Saved submission_blended_final.csv with multi-seed average.")

# Report metrics
print("\n" + "=" * 80)
print("FINAL REPORT")
print("=" * 80)
print(f"  Top 3 Seeds Selected:        {top_3_seeds}")
print(f"  Highway Validation R2:        {r2_score(y_hw_va, blend_hw):.6f}")
print(f"  Combined Final R2:            {new_comb_r2:.6f}")
print(f"  Improvement vs 0.874413:     {new_comb_r2 - 0.874413:+.6f}")
print(f"  demand==1.0 Mean Prediction:  {blend_hw[y_hw_va == 1.0].mean():.4f}")
print(f"  Submission Shape:             {submission.shape}")
print("=" * 80)
