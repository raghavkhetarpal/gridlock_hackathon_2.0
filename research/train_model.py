import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("XGBOOST TRAINING PIPELINE")
print("=" * 80)

# ============================================================
# 1. Load processed data
# ============================================================
print("\n[1] Loading processed data...")
train_full = pd.read_csv(r'd:\gridathon\dataset\train_processed.csv')
test_processed = pd.read_csv(r'd:\gridathon\dataset\test_processed.csv')

X_full = train_full.drop(columns=['demand'])
y_full = train_full['demand']

print(f"  Train full: X={X_full.shape}, y={y_full.shape}")
print(f"  Test:       {test_processed.shape}")

# ============================================================
# 2. Validation split by day
# ============================================================
print("\n[2] Splitting by day...")

train_mask = X_full['is_day_49'] == 0
val_mask = X_full['is_day_49'] == 1

X_train = X_full[train_mask]
y_train = y_full[train_mask]
X_val = X_full[val_mask]
y_val = y_full[val_mask]

print(f"  X_train (Day 48): {X_train.shape}")
print(f"  X_val   (Day 49): {X_val.shape}")
print(f"  y_train: {y_train.shape}, y_val: {y_val.shape}")

# ============================================================
# 3. Train XGBoost with early stopping
# ============================================================
print("\n[3] Training XGBoost with early stopping...")

params = {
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
    'early_stopping_rounds': 50,
}

model = xgb.XGBRegressor(**params)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

# Get best iteration
try:
    best_iteration = model.best_iteration
except AttributeError:
    best_iteration = params['n_estimators']
print(f"\n  Best iteration: {best_iteration}")

# ============================================================
# 4. Evaluate on validation set
# ============================================================
print("\n[4] Validation evaluation...")

y_val_pred = model.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_rmse = np.sqrt(np.mean((y_val - y_val_pred) ** 2))
val_mae = np.mean(np.abs(y_val - y_val_pred))

print(f"  *** Validation R² score: {val_r2:.6f} ***")
print(f"  Validation RMSE:         {val_rmse:.6f}")
print(f"  Validation MAE:          {val_mae:.6f}")
print(f"  Best iteration:          {best_iteration}")

# Feature importances
print(f"\n  Top 15 Feature Importances (gain):")
importance = model.feature_importances_
feat_imp = pd.Series(importance, index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(feat_imp.head(15).items()):
    print(f"    {i+1:3d}. {feat:30s} {imp:.4f}")

# ============================================================
# 5. Retrain final model on ALL train data
# ============================================================
print("\n[5] Retraining final model on ALL train data...")

# Drop is_day_49 since test is all Day 49 (constant=1, useless)
cols_to_drop_final = ['is_day_49']
X_full_final = X_full.drop(columns=cols_to_drop_final)
test_final = test_processed.drop(columns=cols_to_drop_final)

print(f"  Dropped '{cols_to_drop_final}' — X_full_final: {X_full_final.shape}, test_final: {test_final.shape}")

# Use best_iteration as n_estimators (no early stopping needed)
final_params = params.copy()
final_params['n_estimators'] = best_iteration
final_params.pop('early_stopping_rounds', None)

final_model = xgb.XGBRegressor(**final_params)
final_model.fit(X_full_final, y_full, verbose=100)

# Generate predictions
print("\n  Generating predictions on test set...")
test_preds = final_model.predict(test_final)

print(f"  Predictions - min: {test_preds.min():.6f}, max: {test_preds.max():.6f}, mean: {test_preds.mean():.6f}")

# Clip predictions to [0, 1] range (demand is bounded)
test_preds = np.clip(test_preds, 0, 1)
print(f"  After clipping - min: {test_preds.min():.6f}, max: {test_preds.max():.6f}")

# ============================================================
# 6. Create submission
# ============================================================
print("\n[6] Creating submission...")

test_orig = pd.read_csv(r'd:\gridathon\dataset\test.csv')
test_orig.columns = test_orig.columns.str.strip().str.lower().str.replace(' ', '_')

submission = pd.DataFrame({
    'Index': test_orig['index'],
    'demand': test_preds
})

print(f"  Submission shape: {submission.shape}")
print(f"  Submission columns: {list(submission.columns)}")
assert submission.shape == (41778, 2), f"Expected (41778, 2), got {submission.shape}"

submission.to_csv(r'd:\gridathon\submission.csv', index=False)
print(f"  Saved submission.csv")

print(f"\n  Submission head:")
print(submission.head(10).to_string())

print(f"\n  Submission tail:")
print(submission.tail(5).to_string())

print("\n" + "=" * 80)
print("TRAINING & SUBMISSION COMPLETE!")
print("=" * 80)
