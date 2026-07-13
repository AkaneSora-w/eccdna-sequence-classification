import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from collections import Counter
import math

def get_gc_content(seq):
    if not seq: return 0
    return (seq.count('G') + seq.count('C')) / len(seq)

def get_entropy(seq):
    if not seq: return 0
    probs = [c/len(seq) for c in Counter(seq).values()]
    return -sum(p * math.log2(p) for p in probs)

def get_circular_propensity(seq):
    table = {'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34, 'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
             'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23, 'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06}
    if len(seq) < 2: return 0
    return np.mean([table.get(seq[i:i+2], 0) for i in range(len(seq)-1)])

def get_gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0

def get_homopolymers(seq):
    if not seq: return 0
    # Conta quante volte appaiono k-meri ripetuti (es. AAAA, TTTT...)
    count = 0
    for nuc in ['A', 'C', 'G', 'T']:
        count += seq.count(nuc * 4)
    return count / len(seq) # Normalizzato per la lunghezza

# --- 2. Funzione per dividere in porzioni e prendere il MAX ---
def extract_max_feature_from_portions(seq, window_size, feature_func):
    if len(seq) <= window_size:
        return feature_func(seq)
    
    # Dividiamo la sequenza in finestre non sovrapposte
    portions = [seq[i:i+window_size] for i in range(0, len(seq) - window_size + 1, window_size)]
    
    # Calcoliamo la feature per ogni porzione e prendiamo il massimo
    feature_values = [feature_func(p) for p in portions]
    return max(feature_values)

def run_multi_portion_study(file_path, window_size):
    print(f"\n--- ANALISI A PORZIONI (Finestra: {window_size} bp) ---")
    df = pd.read_parquet(file_path)
    
    X = pd.DataFrame()
    print("Calcolo Feature 1/5: GC Content (Max)...")
    X['gc'] = df['sequence'].apply(lambda s: extract_max_feature_from_portions(s, window_size, get_gc_content))
    
    print("Calcolo Feature 2/5: Entropy (Max)...")
    X['entropy'] = df['sequence'].apply(lambda s: extract_max_feature_from_portions(s, window_size, get_entropy))
    
    print("Calcolo Feature 3/5: Propensity (Max)...")
    X['propensity'] = df['sequence'].apply(lambda s: extract_max_feature_from_portions(s, window_size, get_circular_propensity))
    
    print("Calcolo Feature 4/5: GC Skew (Max)...")
    X['skew'] = df['sequence'].apply(lambda s: extract_max_feature_from_portions(s, window_size, get_gc_skew))
    
    print("Calcolo Feature 5/5: Homopolymers (Max)...")
    X['homo'] = df['sequence'].apply(lambda s: extract_max_feature_from_portions(s, window_size, get_homopolymers))

    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    

    model = XGBClassifier(n_estimators=100, random_state=42)
    
    print("\n--- RISULTATI PER PORZIONE ---")
    for col in X.columns:
        model.fit(X_train[[col]], y_train)
        auc = roc_auc_score(y_test, model.predict_proba(X_test[[col]])[:, 1])
        print(f"Feature: {col.upper():<12} | AUC (Max in portion): {auc:.4f}")
    
    model.fit(X_train, y_train)
    auc_total = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"\nMODELLO COMPLETO (Tutte e 5) | AUC: {auc_total:.4f}")

if __name__ == "__main__":
    dataset_path = "dataset_atlas_long_hg19_clean.parquet"
    run_multi_portion_study(dataset_path, 1000)
