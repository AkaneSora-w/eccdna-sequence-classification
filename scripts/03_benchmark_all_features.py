import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

def esegui_benchmark_totale(file_path, nome_dataset):
    print(f"\n{'='*60}")
    print(f"BENCHMARK - DATASET {nome_dataset}")
    print(f"{'='*60}")
    
    df = pd.read_parquet(file_path)
    
    features_biologiche = [
        'entropy', 
        'gc_content', 
        'gc_skew', 
        'homopolymers', 
        'circular_propensity'
    ]
        
    X = df[features_biologiche].values
    y = df['label'].values
    
    print(f"Numero totale di feature utilizzate: {len(features_biologiche)}")
    print(f"Elenco feature: {features_biologiche}\n")

    # Split e Scaling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Modelli
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42),
        #"MLP (Scikit-Learn)": MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, random_state=42),
        "MLP (Scikit-Learn)": MLPClassifier(
            hidden_layer_sizes=(50, 20), 
            max_iter=500, 
            early_stopping=True,
            random_state=42
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5)
    }

    # Intestazione Tabella
    header = f"{'Modello':<25} | {'Acc':<7} | {'AUC':<7} | {'Prec':<7} | {'Rec':<7} | {'F1':<7}"
    print(header)
    print("-" * len(header))

    for name, model in models.items():
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Calcolo metriche
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_probs)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"{name:<25} | {acc:<7.4f} | {auc:<7.4f} | {prec:<7.4f} | {rec:<7.4f} | {f1:<7.4f}")

# Esecuzione
esegui_benchmark_totale('dataset_short_with_features.parquet', "SHORT")
esegui_benchmark_totale('dataset_long_with_features.parquet', "LONG")

#esegui_benchmark_totale('dataset_short_clean_with_features.parquet', "SHORT CLEAN")
#esegui_benchmark_totale('dataset_long_clean_with_features.parquet', "LONG CLEAN")
