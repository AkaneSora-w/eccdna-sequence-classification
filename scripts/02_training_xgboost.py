import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

# -----------------------
# FEATURE LIST
# -----------------------

features = [
    'entropy',
    'gc_content',
    'gc_skew',
    'homopolymers',
    'circular_propensity'
]

# -----------------------
# TRAIN FUNCTION
# -----------------------

def train_model(dataset_path, dataset_name):

    print("\n==============================")
    print(f"Dataset: {dataset_name}")
    print("==============================")

    print("Caricamento dataset...")
    df = pd.read_parquet(dataset_path)

    X = df[features].dropna()
    y = df['label'].loc[X.index]

    # -----------------------
    # TRAIN TEST SPLIT
    # -----------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # -----------------------
    # MODEL
    # -----------------------

    print("\nAllenamento modello XGBoost...")

    model = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    # -----------------------
    # MODEL SAVE
    # -----------------------
    
    model_filename = f"xgb_model_{dataset_name.lower()}.json"
    model.save_model(model_filename)
    print(f"MODELLO SALVATO: {model_filename}")


    # -----------------------
    # EVALUATION
    # -----------------------

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n--- RISULTATI ---")

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}")
    print(f"F1-score: {f1_score(y_test, y_pred):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # -----------------------
    # FEATURE IMPORTANCE
    # -----------------------

    importances = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values(ascending=False)

    print("\nFeature Importance:")
    print(importances)

    plt.figure(figsize=(8,6))
    importances.plot(kind="barh")

    plt.title(f"Feature Importance ({dataset_name})")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(f"feature_importance_{dataset_name}.png")
    plt.close()

    print(f"Grafico salvato: feature_importance_{dataset_name}.png")


# -----------------------
# RUN
# -----------------------

train_model(
    "dataset_short_with_features.parquet",
    "SHORT"
)

train_model(
    "dataset_long_with_features.parquet",
    "LONG"
)
