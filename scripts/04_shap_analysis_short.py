import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# -----------------------
# LOAD DATASET
# -----------------------

print("Caricamento dataset...")

df = pd.read_parquet("dataset_short_with_features.parquet")

features = [
    'entropy',
    'gc_content',
    'gc_skew',
    'homopolymers',
    'circular_propensity'
]

X = df[features].dropna()
y = df['label'].loc[X.index]

# -----------------------
# TRAIN TEST SPLIT
# -----------------------

print("Split train/test...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# -----------------------
# TRAIN MODEL
# -----------------------

print("Allenamento modello XGBoost...")

model = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------
# SAMPLE DATA FOR SHAP
# -----------------------

print("Campionamento dati per SHAP...")

X_sample = X_test.sample(
    min(1000, len(X_test)),
    random_state=42
)

# -----------------------
# SHAP EXPLAINER
# -----------------------

print("Calcolo SHAP values...")

explainer = shap.Explainer(model, X_sample)
shap_values = explainer(X_sample)

# -----------------------
# SHAP SUMMARY PLOT
# -----------------------

print("Generazione summary plot...")

shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.title("SHAP Summary Plot - Short Dataset")
plt.tight_layout()
plt.savefig("shap_summary_short.png", dpi=300)
plt.close()

# -----------------------
# SHAP BAR IMPORTANCE
# -----------------------

print("Generazione feature importance...")

shap.plots.bar(
    shap_values,
    show=False
)

plt.title("SHAP Feature Importance - Short Dataset")
plt.tight_layout()
plt.savefig("shap_importance_short.png", dpi=300)
plt.close()

# -----------------------
# DEPENDENCE PLOT (GC Content)
# -----------------------

print("Generazione dependence plot (GC Content)...")

shap.plots.scatter(
    shap_values[:, "gc_content"],
    show=False
)

plt.title("SHAP Dependence Plot - GC Content")
plt.tight_layout()
plt.savefig("shap_dependence_gc_content_short.png", dpi=300)
plt.close()

print("\nAnalisi SHAP completata!")
print("File generati:")
print(" - shap_summary_short.png")
print(" - shap_importance_short.png")
print(" - shap_dependence_gc_content_short.png")
