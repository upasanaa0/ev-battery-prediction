"""
Trains XGBoost to predict EV battery consumption.
Outputs: trained model + 4 visualisation plots including SHAP (Explainable AI).
Run: python models/train_model.py
"""

import os, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

DATA_PATH  = "data/ev_dataset.csv"
MODEL_PATH = "models/ev_model.pkl"
OUT_DIR    = "outputs"

FEATURES = [
    "distance_km", "avg_speed_kmph", "traffic_density", "stop_count",
    "elevation_gain_m", "temperature_c", "ac_usage", "vehicle_load_kg",
    "battery_capacity_kwh", "battery_level_start",
]
TARGET = "battery_consumed_kwh"


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f" Loaded {len(df):,} rows")
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train(X_train, y_train):
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, verbose=False)
    return model


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    print(f"\n Results:")
    print(f"   MAE  : {mae:.4f} kWh")
    print(f"   RMSE : {rmse:.4f} kWh")
    print(f"   R²   : {r2:.4f}")
    return y_pred


def plot_actual_vs_predicted(y_test, y_pred):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.35, s=12, color="#1565C0")
    lim = max(y_test.max(), y_pred.max()) * 1.05
    plt.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect fit")
    plt.xlabel("Actual (kWh)"); plt.ylabel("Predicted (kWh)")
    plt.title("Actual vs Predicted — Battery Consumption", fontweight="bold")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/actual_vs_predicted.png", dpi=150); plt.close()
    print(f" Saved: {OUT_DIR}/actual_vs_predicted.png")


def plot_feature_importance(model):
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(9, 6))
    imp.plot(kind="barh", color="#43A047")
    plt.xlabel("Importance Score")
    plt.title("XGBoost Feature Importance", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=150); plt.close()
    print(f" Saved: {OUT_DIR}/feature_importance.png")


def plot_residuals(y_test, y_pred):
    residuals = y_test.values - y_pred
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, kde=True, bins=50, color="#E53935")
    plt.axvline(0, color="black", ls="--", lw=1.2)
    plt.xlabel("Residual (Actual − Predicted) kWh")
    plt.title("Residual Distribution", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/residuals.png", dpi=150); plt.close()
    print(f" Saved: {OUT_DIR}/residuals.png")


def plot_shap(model, X_test):
    """
    SHAP = Explainable AI.
    Shows which features pushed each prediction up or down, and by how much.
    This is what makes this project stand out in interviews.
    """
    print("\n Computing SHAP values…")
    explainer = shap.TreeExplainer(model)
    sample    = X_test.sample(500, random_state=42)
    shap_vals = explainer.shap_values(sample)

    # Beeswarm plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, sample, feature_names=FEATURES,
                      plot_type="dot", show=False)
    plt.title("SHAP Summary — Feature Impact per Prediction")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f" Saved: {OUT_DIR}/shap_summary.png")

    # Bar plot
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, sample, feature_names=FEATURES,
                      plot_type="bar", show=False)
    plt.title("Mean |SHAP| — Global Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f" Saved: {OUT_DIR}/shap_bar.png")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("=" * 50)
    print("  EV Battery Model — Training Pipeline")
    print("=" * 50)

    X_train, X_test, y_train, y_test = load_data()

    print("\n Training XGBoost…")
    model = train(X_train, y_train)

    y_pred = evaluate(model, X_test, y_test)

    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    print(f"\n🔁 5-Fold CV R²: {cv.mean():.4f} ± {cv.std():.4f}")

    plot_actual_vs_predicted(y_test, y_pred)
    plot_feature_importance(model)
    plot_residuals(y_test, y_pred)
    plot_shap(model, X_test)

    joblib.dump(model, MODEL_PATH)
    print(f"\n Model saved: {MODEL_PATH}")
    print(" Training complete! Check the outputs/ folder.")