import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from scipy.optimize import minimize
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ENSEMBLE TRAINING PIPELINE")
print("=" * 80)

# ============================================================
# 1. Load data
# ============================================================
print("\n[1] Loading processed data...")
train_proc = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_proc = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

X_full = train_proc.drop(columns=['demand'])
y_full = train_proc['demand']

train_mask = X_full['is_day_49'] == 0
val_mask = X_full['is_day_49'] == 1

X_train = X_full[train_mask]
y_train = y_full[train_mask]
X_val = X_full[val_mask]
y_val = y_full[val_mask]

print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

# ============================================================
# 2. Train Models with Early Stopping
# ============================================================
print("\n[2] Training base models on Day 48 -> Day 49 split...")

# --- XGBoost ---
print("\n  >> Training XGBoost...")
xgb_params = {
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 5,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'hist',
    'early_stopping_rounds': 50
}
xgb_model = xgb.XGBRegressor(**xgb_params)
xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
xgb_best_iter = getattr(xgb_model, 'best_iteration', 1000)
xgb_pred = np.clip(xgb_model.predict(X_val), 0, 1)
xgb_r2 = r2_score(y_val, xgb_pred)

# --- LightGBM ---
print("\n  >> Training LightGBM...")
lgb_params = {
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'num_leaves': 63,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 20,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'n_jobs': -1
}
lgb_model = lgb.LGBMRegressor(**lgb_params)
lgb_model.fit(X_train, y_train, 
              eval_set=[(X_val, y_val)], 
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=100)])
lgb_best_iter = lgb_model.best_iteration_
lgb_pred = np.clip(lgb_model.predict(X_val), 0, 1)
lgb_r2 = r2_score(y_val, lgb_pred)

# --- CatBoost ---
print("\n  >> Training CatBoost...")
cat_params = {
    'iterations': 1000,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'early_stopping_rounds': 50,
    'verbose': 100
}
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_train, y_train, eval_set=(X_val, y_val))
cat_best_iter = cat_model.get_best_iteration()
cat_pred = np.clip(cat_model.predict(X_val), 0, 1)
cat_r2 = r2_score(y_val, cat_pred)

print("\n" + "-" * 40)
print("  Individual Validation R2 Scores:")
print(f"    XGBoost:  {xgb_r2:.6f} (best iter: {xgb_best_iter})")
print(f"    LightGBM: {lgb_r2:.6f} (best iter: {lgb_best_iter})")
print(f"    CatBoost: {cat_r2:.6f} (best iter: {cat_best_iter})")
print("-" * 40)

# ============================================================
# 3. Optimize Ensemble Weights
# ============================================================
print("\n[3] Optimizing ensemble weights...")

predictions = np.column_stack([xgb_pred, lgb_pred, cat_pred])

def objective(weights):
    ensemble_pred = np.dot(predictions, weights)
    return -r2_score(y_val, ensemble_pred)

constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
bounds = [(0, 1), (0, 1), (0, 1)]
initial_guess = [0.33, 0.33, 0.34]

result = minimize(objective, initial_guess, bounds=bounds, constraints=constraints)
opt_weights = result.x
ensemble_pred_val = np.dot(predictions, opt_weights)
ensemble_r2 = r2_score(y_val, ensemble_pred_val)

print(f"  Optimal Weights [XGB, LGB, CAT]: {opt_weights.round(4)}")
print(f"  *** Ensemble Validation R2: {ensemble_r2:.6f} ***")

# ============================================================
# 4. Retrain on FULL Data
# ============================================================
print("\n[4] Retraining on FULL train data...")

cols_to_drop = ['is_day_49']
X_full_final = X_full.drop(columns=cols_to_drop)
test_final = test_proc.drop(columns=cols_to_drop)

# XGBoost Final
xgb_final_params = xgb_params.copy()
xgb_final_params['n_estimators'] = xgb_best_iter
xgb_final_params.pop('early_stopping_rounds', None)
xgb_final = xgb.XGBRegressor(**xgb_final_params)
print("  -> Retraining XGBoost...")
xgb_final.fit(X_full_final, y_full, verbose=0)
xgb_test_pred = np.clip(xgb_final.predict(test_final), 0, 1)

# LightGBM Final
lgb_final_params = lgb_params.copy()
lgb_final_params['n_estimators'] = lgb_best_iter
lgb_final = lgb.LGBMRegressor(**lgb_final_params)
print("  -> Retraining LightGBM...")
lgb_final.fit(X_full_final, y_full)
lgb_test_pred = np.clip(lgb_final.predict(test_final), 0, 1)

# CatBoost Final
cat_final_params = cat_params.copy()
cat_final_params['iterations'] = cat_best_iter
cat_final_params.pop('early_stopping_rounds', None)
cat_final = CatBoostRegressor(**cat_final_params)
print("  -> Retraining CatBoost...")
cat_final.fit(X_full_final, y_full, verbose=0)
cat_test_pred = np.clip(cat_final.predict(test_final), 0, 1)

# ============================================================
# 5. Create Final Submission
# ============================================================
print("\n[5] Creating submission...")

test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
test_orig.columns = test_orig.columns.str.strip().str.lower().str.replace(' ', '_')

final_test_preds = (
    opt_weights[0] * xgb_test_pred + 
    opt_weights[1] * lgb_test_pred + 
    opt_weights[2] * cat_test_pred
)
final_test_preds = np.clip(final_test_preds, 0, 1)

submission = pd.DataFrame({
    'Index': test_orig['index'],
    'demand': final_test_preds
})

assert submission.shape == (41778, 2), f"Expected (41778, 2), got {submission.shape}"
submission.to_csv(r'd:\gridathon\submission_ensemble.csv', index=False)

print(f"  Saved submission_ensemble.csv: {submission.shape}")
print(submission.head(10).to_string())

print("\n" + "=" * 80)
print("ENSEMBLE PIPELINE COMPLETE!")
print("=" * 80)
