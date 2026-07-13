import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import warnings

warnings.filterwarnings("ignore")

def validazione_visuale(file_path, nome_dataset):
    print(f"\n--- Validazione: {nome_dataset} ---")
    
    # 1. Caricamento e Scaling
    df = pd.read_parquet(file_path)
    cols = ['entropy', 'gc_content', 'gc_skew', 'homopolymers', 'circular_propensity']
    X = df[cols].dropna()
    y = df['label'].loc[X.index]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 2. Training MLP
    mlp = MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, early_stopping=True, random_state=42)
    mlp.fit(X_train, y_train)

    # 3. Matrice di Confusione
    y_pred = mlp.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Lineare', 'eccDNA'])
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    ax.set_title(f'Matrice di Confusione - {nome_dataset} (MLP)')
    plt.savefig(f'confusion_matrix_{nome_dataset.lower()}.png')
    plt.close()

    # 4. Curva ROC
    y_prob = mlp.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Curva ROC - {nome_dataset}')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(f'roc_curve_{nome_dataset.lower()}.png')
    plt.close()
    
    print(f"Grafici per {nome_dataset} salvati!")

# Esecuzione
validazione_visuale('dataset_short_with_features.parquet', "SHORT")
validazione_visuale('dataset_long_with_features.parquet', "LONG")
