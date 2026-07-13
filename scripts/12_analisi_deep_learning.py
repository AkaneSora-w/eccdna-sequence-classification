import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# 1. Caricamento
df = pd.read_parquet('dataset_short_with_features.parquet')
cols = ['entropy', 'circular_propensity', 'gc_content', 'homopolymers', 'gc_skew']
X = df[cols].dropna()
y = df['label'].loc[X.index]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Training Rete Neurale (MLP)
print("Allenamento Rete Neurale (MLP)...")
mlp = MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, random_state=42)
mlp.fit(X_train, y_train)

# 3. Info dettagliate
y_pred = mlp.predict(X_test)
y_prob = mlp.predict_proba(X_test)[:, 1]

print("\n--- PERFORMANCE DETTAGLIATA RETE NEURALE ---")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print("\nReport di Classificazione:")
print(classification_report(y_test, y_pred))

# 4. Nota per SHAP
print("\nInfo sulla Rete Neurale.")
