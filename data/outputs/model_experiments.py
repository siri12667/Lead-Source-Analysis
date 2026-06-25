import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             mean_absolute_percentage_error)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

import os
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', font_scale=1.1)
os.makedirs('outputs', exist_ok=True)

df = pd.read_csv('data/leads_data.csv')
print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns\n")

# ============================================================
# Preprocessing
# ============================================================
df_model = df.drop(columns=['lead_id'])

categorical_cols = df_model.select_dtypes(include='object').columns.tolist()
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    label_encoders[col] = le

X = df_model.drop(columns=['lead_score'])
y = df_model['lead_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"Features:     {X_train.shape[1]}")
print()

# ============================================================
# Model Definitions
# ============================================================
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.1),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
}

needs_scaling = {'Linear Regression', 'Ridge Regression', 'Lasso Regression'}

# ============================================================
# Training & Evaluation
# ============================================================
results = []

for name, model in models.items():
    if name in needs_scaling:
        Xtr, Xte = X_train_scaled, X_test_scaled
    else:
        Xtr, Xte = X_train, X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100

    if name in needs_scaling:
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5,
                                    scoring='neg_mean_absolute_error', n_jobs=-1)
    else:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5,
                                    scoring='neg_mean_absolute_error', n_jobs=-1)
    cv_mae = -cv_scores.mean()

    results.append({
        'Model': name,
        'MAE': round(mae, 3),
        'RMSE': round(rmse, 3),
        'R2 Score': round(r2, 4),
        'MAPE (%)': round(mape, 2),
        'CV MAE': round(cv_mae, 3),
    })
    print(f"  {name:25s}  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.4f}  MAPE={mape:.2f}%")

results_df = pd.DataFrame(results).sort_values('R2 Score', ascending=False).reset_index(drop=True)
results_df.index += 1
print("\n" + "=" * 80)
print("MODEL COMPARISON (sorted by R² Score)")
print("=" * 80)
print(results_df.to_string())
results_df.to_csv('outputs/model_comparison.csv', index=True)

# ============================================================
# Visualization 1: Model Comparison Bar Charts
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
sorted_df = results_df.sort_values('R2 Score', ascending=True)

colors = sns.color_palette('viridis', len(sorted_df))
sorted_df.plot(x='Model', y='R2 Score', kind='barh', ax=axes[0, 0], color=colors, legend=False)
axes[0, 0].set_title('R² Score by Model (higher is better)')
axes[0, 0].set_xlabel('R² Score')

sorted_mae = results_df.sort_values('MAE', ascending=False)
sorted_mae.plot(x='Model', y='MAE', kind='barh', ax=axes[0, 1], color=sns.color_palette('magma', len(sorted_mae)), legend=False)
axes[0, 1].set_title('MAE by Model (lower is better)')
axes[0, 1].set_xlabel('Mean Absolute Error')

sorted_rmse = results_df.sort_values('RMSE', ascending=False)
sorted_rmse.plot(x='Model', y='RMSE', kind='barh', ax=axes[1, 0], color=sns.color_palette('plasma', len(sorted_rmse)), legend=False)
axes[1, 0].set_title('RMSE by Model (lower is better)')
axes[1, 0].set_xlabel('Root Mean Squared Error')

sorted_cv = results_df.sort_values('CV MAE', ascending=False)
sorted_cv.plot(x='Model', y='CV MAE', kind='barh', ax=axes[1, 1], color=sns.color_palette('cividis', len(sorted_cv)), legend=False)
axes[1, 1].set_title('Cross-Validation MAE (lower is better)')
axes[1, 1].set_xlabel('CV MAE')

plt.tight_layout()
plt.savefig('outputs/16_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nModel comparison chart saved")

# ============================================================
# Visualization 2: Actual vs Predicted (Top 4 Models)
# ============================================================
top_models_names = results_df.head(4)['Model'].tolist()
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

for idx, name in enumerate(top_models_names):
    ax = axes[idx // 2, idx % 2]
    model = models[name]

    if name in needs_scaling:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)

    ax.scatter(y_test, y_pred, alpha=0.3, s=10, c='#3498db')
    ax.plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect Prediction')
    r2 = r2_score(y_test, y_pred)
    ax.set_title(f'{name}\nR² = {r2:.4f}')
    ax.set_xlabel('Actual Lead Score')
    ax.set_ylabel('Predicted Lead Score')
    ax.legend()

plt.tight_layout()
plt.savefig('outputs/17_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print("Actual vs Predicted chart saved")

# ============================================================
# Visualization 3: Residual Analysis (Best Model)
# ============================================================
best_name = results_df.iloc[0]['Model']
best_model = models[best_name]

if best_name in needs_scaling:
    y_pred_best = best_model.predict(X_test_scaled)
else:
    y_pred_best = best_model.predict(X_test)

residuals = y_test - y_pred_best

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].scatter(y_pred_best, residuals, alpha=0.3, s=10)
axes[0].axhline(y=0, color='red', linestyle='--')
axes[0].set_title(f'Residuals vs Predicted ({best_name})')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Residual')

axes[1].hist(residuals, bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[1].axvline(x=0, color='red', linestyle='--')
axes[1].set_title('Residual Distribution')
axes[1].set_xlabel('Residual')
axes[1].set_ylabel('Count')

from scipy import stats
stats.probplot(residuals, plot=axes[2])
axes[2].set_title('Q-Q Plot of Residuals')
plt.tight_layout()
plt.savefig('outputs/18_residual_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Residual analysis chart saved")

# ============================================================
# Visualization 4: Feature Importance (Top Tree Models)
# ============================================================
tree_models = ['Decision Tree', 'Random Forest']
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for idx, name in enumerate(tree_models):
    ax = axes[idx]
    model = models[name]
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=True)
    feat_imp.tail(15).plot(kind='barh', ax=ax, color=sns.color_palette('viridis', 15))
    ax.set_title(f'Feature Importance — {name}')
    ax.set_xlabel('Importance')

plt.tight_layout()
plt.savefig('outputs/19_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Feature importance chart saved")

# ============================================================
# Visualization 5: Prediction Error Distribution
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
for name in top_models_names:
    model = models[name]
    if name in needs_scaling:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    errors = y_test - y_pred
    ax.hist(errors, bins=50, alpha=0.5, label=name)

ax.axvline(x=0, color='black', linestyle='--')
ax.set_title('Prediction Error Distribution — Top Models')
ax.set_xlabel('Error (Actual - Predicted)')
ax.set_ylabel('Count')
ax.legend()
plt.tight_layout()
plt.savefig('outputs/20_error_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Error distribution chart saved")

print("\n" + "=" * 80)
print(f"BEST MODEL: {best_name}")
print(f"  R² Score: {results_df.iloc[0]['R2 Score']}")
print(f"  MAE:      {results_df.iloc[0]['MAE']}")
print(f"  RMSE:     {results_df.iloc[0]['RMSE']}")
print(f"  MAPE:     {results_df.iloc[0]['MAPE (%)']}%")
print("=" * 80)
print(f"\nAll outputs saved to outputs/ directory")
