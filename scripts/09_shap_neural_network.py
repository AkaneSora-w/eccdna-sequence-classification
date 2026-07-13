import pandas as pd
import numpy as np
import shap
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def analizza_shap_mlp(file_path, nome_dataset):
    print(f"\n{'='*50}")
    print(f"ANALISI SHAP MLP - DATASET {nome_dataset}")
    print(f"{'='*50}")

    # 1. Caricamento e Preprocessing
    df = pd.read_parquet(file_path)
    cols = ['entropy', 'gc_content', 'gc_skew', 'homopolymers', 'circular_propensity']
    X = df[cols].dropna()
    y = df['label'].loc[X.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Fondamentale per MLP: Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Riportiamo in DataFrame per SHAP (mantiene i nomi delle colonne)
    X_train_final = pd.DataFrame(X_train_scaled, columns=cols)
    X_test_final = pd.DataFrame(X_test_scaled, columns=cols)

    # 2. Allenamento MLP (Parametri coerenti con il benchmark)
    print(f"Allenamento MLP su {nome_dataset}...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(50, 20), 
        max_iter=500, 
        early_stopping=True, 
        random_state=42
    )
    mlp.fit(X_train_final, y_train)

    # 3. SHAP con KernelExplainer (Agnostico per reti neurali)
    print(f"Calcolo SHAP (200 campioni)... Attendi.")
    # Riassumiamo il background per velocizzare (10 centroidi)
    X_train_summary = shap.kmeans(X_train_final, 10) 

    def model_predict(data):
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data, columns=cols)
        return mlp.predict_proba(data)[:, 1]


    explainer = shap.KernelExplainer(model_predict, X_train_summary)
    
    # Campioniamo 200 punti dal test set per il grafico
    X_test_sample = X_test_final.sample(200, random_state=42)
    shap_values = explainer.shap_values(X_test_sample)

    # 4. Grafico e salvataggio
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_sample, show=False)
    plt.title(f"SHAP Interpretation: MLP - {nome_dataset} (200 samples)")
    plt.tight_layout()
    
    file_output = f"shap_mlp_{nome_dataset.lower()}_200.png"
    plt.savefig(file_output)
    plt.close()
    print(f"Grafico '{file_output}' salvato correttamente.")

# --- ESECUZIONE ---
analizza_shap_mlp('dataset_short_with_features.parquet', "SHORT")
analizza_shap_mlp('dataset_long_with_features.parquet', "LONG")
