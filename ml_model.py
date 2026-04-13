import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

# ── 1. Generate realistic dataset (100 athletes) ───────────────
np.random.seed(42)
n = 100

# Top performers tend to have: low speed number, high strength,
# high endurance, few recovery days, few injuries
top = np.random.binomial(1, 0.5, n)

data = pd.DataFrame({
    "speed":         np.where(top, np.random.normal(9.6, 0.3, n),
                                   np.random.normal(10.6, 0.3, n)),
    "strength":      np.where(top, np.random.normal(88,   5,   n),
                                   np.random.normal(65,   5,   n)),
    "endurance":     np.where(top, np.random.normal(87,   5,   n),
                                   np.random.normal(63,   5,   n)),
    "recovery_days": np.where(top, np.random.normal(1.2,  0.4, n),
                                   np.random.normal(3.5,  0.8, n)).clip(1, 7),
    "injuries":      np.where(top, np.random.normal(0.3,  0.5, n),
                                   np.random.normal(2.5,  1.0, n)).clip(0, 6),
    "top_performer": top
}).round(2)

print(f"Dataset: {len(data)} athletes, "
      f"{data['top_performer'].sum()} top performers, "
      f"{(~data['top_performer'].astype(bool)).sum()} not top")

# ── 2. Features & split ────────────────────────────────────────
X = data.drop(columns=["top_performer"])
y = data["top_performer"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 3. Baseline models (no tuning) ────────────────────────────
print("\n=== Baseline ROC-AUC (no tuning) ===")

lr_base = LogisticRegression(random_state=42)
rf_base = RandomForestClassifier(random_state=42)
xgb_base = XGBClassifier(random_state=42, verbosity=0, eval_metric="logloss")

for name, model, X_tr, X_te in [
    ("Logistic Regression", lr_base,  X_train_s, X_test_s),
    ("Random Forest",       rf_base,  X_train,   X_test),
    ("XGBoost",             xgb_base, X_train,   X_test),
]:
    model.fit(X_tr, y_train)
    proba = model.predict_proba(X_te)[:, 1]
    score = round(roc_auc_score(y_test, proba), 3)
    print(f"  {name:<22}: {score}")

# ── 4. Hyperparameter tuning with GridSearchCV ─────────────────
# GridSearchCV tries every combination and picks the best
# cv=5 means 5-fold cross validation on each combination

print("\n=== Hyperparameter Tuning ===")

# Tune Random Forest
rf_params = {
    "n_estimators": [50, 100, 200],     # number of trees
    "max_depth":    [2, 3, 5, None],    # tree depth (None = unlimited)
    "min_samples_split": [2, 5, 10],    # min samples to split a node
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params,
    cv=5,                    # 5-fold cross validation
    scoring="roc_auc",       # optimize for ROC-AUC
    n_jobs=-1                # use all CPU cores
)
rf_grid.fit(X_train, y_train)
print(f"  Random Forest best params:  {rf_grid.best_params_}")
print(f"  Random Forest best CV score: {round(rf_grid.best_score_, 3)}")

# Tune XGBoost
xgb_params = {
    "n_estimators":  [50, 100, 200],
    "max_depth":     [2, 3, 5],
    "learning_rate": [0.01, 0.1, 0.2],   # smaller = slower but more precise
}

xgb_grid = GridSearchCV(
    XGBClassifier(random_state=42, verbosity=0, eval_metric="logloss"),
    xgb_params,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)
xgb_grid.fit(X_train, y_train)
print(f"\n  XGBoost best params:        {xgb_grid.best_params_}")
print(f"  XGBoost best CV score:      {round(xgb_grid.best_score_, 3)}")

# ── 5. Evaluate tuned models on test set ──────────────────────
print("\n=== Tuned Model Performance on Test Set ===")

best_rf  = rf_grid.best_estimator_
best_xgb = xgb_grid.best_estimator_

for name, model, X_te in [
    ("Random Forest (tuned)", best_rf,  X_test),
    ("XGBoost (tuned)",       best_xgb, X_test),
]:
    preds = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    auc   = round(roc_auc_score(y_test, proba), 3)
    print(f"\n{name}  —  ROC-AUC: {auc}")
    print(classification_report(y_test, preds,
          target_names=["Not top", "Top performer"]))

# ── 6. Cross-validation on best model ─────────────────────────
print("=== 5-Fold Cross Validation (tuned XGBoost) ===")
cv_scores = cross_val_score(
    best_xgb, X, y, cv=5, scoring="roc_auc"
)
print(f"  Scores per fold: {cv_scores.round(3)}")
print(f"  Mean:  {round(cv_scores.mean(), 3)}")
print(f"  Std:   {round(cv_scores.std(), 3)}")
print("  (lower std = more stable model)")

# ── 7. Feature importance comparison ──────────────────────────
print("\n=== Feature Importance: RF vs XGBoost (tuned) ===")
importance_df = pd.DataFrame({
    "feature":       X.columns,
    "Random Forest": best_rf.feature_importances_.round(3),
    "XGBoost":       best_xgb.feature_importances_.round(3),
}).sort_values("Random Forest", ascending=False)

print(importance_df.to_string(index=False))

# ── 8. Predict new athlete ────────────────────────────────────
print("\n=== New Athlete Prediction (tuned models) ===")
new_athlete = pd.DataFrame([{
    "speed": 9.7, "strength": 90,
    "endurance": 88, "recovery_days": 1, "injuries": 0
}])

for name, model in [("Random Forest", best_rf), ("XGBoost", best_xgb)]:
    pred = model.predict(new_athlete)[0]
    conf = model.predict_proba(new_athlete)[0][1]
    label = "Top performer" if pred else "Not top"
    print(f"  {name:<22}: {label} ({round(conf*100, 1)}% confidence)")