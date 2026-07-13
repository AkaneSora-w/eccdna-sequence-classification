import pandas as pd
import numpy as np
from collections import Counter
import math
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler # Fondamentale per SVM e MLP

def compare_models(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, eval_metric='logloss'),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, kernel='rbf'),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=42)
    }
    
    performance_table = []
    
    for name, model in models.items():
        print(f"Addestramento {name}...")
        
        # Scegliamo i dati corretti (scalati o no)
        X_tr = X_train_scaled if name in ["SVM", "Neural Network"] else X_train
        X_te = X_test_scaled if name in ["SVM", "Neural Network"] else X_test
        
        model.fit(X_tr, y_train)
        
        # Predizioni
        y_pred = model.predict(X_te)
        probs = model.predict_proba(X_te)[:, 1]
        
        # Calcolo Metriche
        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        
        performance_table.append({
            "Modello": name,
            "AUC": round(auc, 4),
            "Accuracy": round(acc, 4),
            "F1-Score": round(f1, 4),
            "Precision (eccDNA)": round(prec, 4)
        })
    
    # Visualizzazione Tabella
    df_res = pd.DataFrame(performance_table)
    print("\n--- RISULTATI COMPARATIVI ---")
    print(df_res.to_string(index=False))
    
    return df_res

# --- (Assicurati di avere le tue funzioni gc_content, extract_all_features ecc. caricate) ---
# --- 1. FEATURE FUNCTIONS ---
def gc_content(seq):
    return (seq.count('G') + seq.count('C')) / len(seq) if seq else 0

def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)

def circular_propensity(seq):
    table = {'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
             'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
             'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
             'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06}
    if len(seq) < 2:
        return 0
    return np.mean([table.get(seq[i:i+2], 0) for i in range(len(seq)-1)])

def gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0

def homopolymers(seq, k=4):
    if not seq:
        return 0
    count = sum(seq.count(base * k) for base in ['A', 'C', 'G', 'T'])
    return count / len(seq)

def extract_all_features(seq):
    return [
        gc_content(seq),
        shannon_entropy(seq),
        circular_propensity(seq),
        gc_skew(seq),
        homopolymers(seq)
    ]

def find_biological_anchors_with_coords(long_sequence, thresh_gc, init_window=50, step=10, min_anchor_len=100):
    anchors_info = []
    seq_len = len(long_sequence)
    
    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window
        base_seq = long_sequence[current_start:current_end]
        
        if gc_content(base_seq) >= thresh_gc :
            # ESPANSIONE
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]
                
                if gc_content(test_seq) >= thresh_gc:
                    current_end = test_end
                else:
                    break
            
            anchor_seq = long_sequence[current_start:current_end]
            if len(anchor_seq) >= min_anchor_len:
                # Salviamo le coordinate
                anchors_info.append({
                    'seq': anchor_seq,
                    'start': current_start,
                    'end': current_end,
                    'length': len(anchor_seq)
                })
            
            i = current_end
        else:
            i += step
            
    return anchors_info


def build_anchor_dataset(df, thresh_gc, sample_size=2000):
    """
    Scansiona il dataset Long, estrae le ancore e crea un nuovo dataset X, y.
    """
    X_anchors = []
    y_anchors = []
    
    print(f"Estrazione ancore da {sample_size} sequenze...")
    # Usiamo un campione per non metterci ore
    df_sample = df.sample(sample_size, random_state=42)
    
    for _, row in df_sample.iterrows():
        seq = row['sequence']
        label = row['label']
        
        # Usiamo la tua funzione GC-only
        anchors = find_biological_anchors_with_coords(seq, thresh_gc)
        
        for a in anchors:
            features = extract_all_features(a['seq'])
            X_anchors.append(features)
            y_anchors.append(label)
            
    return np.array(X_anchors), np.array(y_anchors)

# --- ESECUZIONE ---
if __name__ == "__main__":
    # 1. Caricamento dati
    df = pd.read_parquet("dataset_atlas_long_hg19_clean.parquet")
    T_GC = 0.5169
    
    # 2. Creazione del dataset delle ancore (usiamo 5000 sequenze)
    X, y = build_anchor_dataset(df, T_GC, sample_size=3000)
    print(f"Dataset creato: {len(X)} ancore trovate.")

    # 3. Split Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Confronto tra i Modelli
    print("\nInizio addestramento comparativo...")
    results = compare_models(X_train, X_test, y_train, y_test)

    # 5. Classifica Finale (Qui l'indentazione era sbagliata)
    # 5. Classifica Finale
    print("\n--- CLASSIFICA FINALE DEI MODELLI ---")
    results_sorted = results.sort_values(by="AUC", ascending=False)

    for _, row in results_sorted.iterrows():
        print(f"{row['Modello']}: AUC = {row['AUC']:.4f}")

    print("\nConfronto completato.!")
