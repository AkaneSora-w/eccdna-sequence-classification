import pandas as pd
import numpy as np
from collections import Counter
import math
from xgboost import XGBClassifier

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

# --- 3. MAIN ---
if __name__ == "__main__":
    
    print("Caricamento modello XGBoost...")
    model = XGBClassifier()
    model.load_model("xgb_model_short.json")

    print("Caricamento dataset LONG...")
    df = pd.read_parquet("dataset_atlas_long_hg19_clean.parquet")

    # Threshold presi dalle short reads
    T_GC = 0.5168
    #T_GC = 0.78
    #T_ENT = 1.9584

    print("\n--- TEST SU PRIME 10 SEQUENZE ---")
    
    for idx, row in df.head(20).iterrows():
        seq = row['sequence']
        label = row['label']
        
        # Usiamo la nuova funzione con le coordinate
        anchors_data = find_biological_anchors_with_coords(seq, T_GC)
        
        print(f"\nSequenza {idx} (Reale: {'eccDNA' if label == 1 else 'Lineare'})")
        
        if not anchors_data:
            print("  Nessuna ancora trovata")
            continue
            
        for a in anchors_data:
            feats = extract_all_features(a['seq'])
            prob = model.predict_proba([feats])[0][1]
            print(f"  > Posizione [{a['start']}:{a['end']}] | Lungo: {a['length']} bp | Prob eccDNA: {prob:.4f}")
