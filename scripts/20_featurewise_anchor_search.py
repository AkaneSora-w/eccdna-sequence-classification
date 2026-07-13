import pandas as pd
import numpy as np
import math
from collections import Counter
from xgboost import XGBClassifier


# =========================================================
# 1. FEATURE FUNCTIONS
# =========================================================

def gc_content(seq):
    return (seq.count('G') + seq.count('C')) / len(seq) if seq else 0


def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)


def circular_propensity(seq):
    table = {
        'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
        'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
        'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
        'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06
    }
    if len(seq) < 2:
        return 0
    return np.mean([table.get(seq[i:i+2], 0) for i in range(len(seq) - 1)])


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


FEATURE_FUNCTIONS = {
    "gc_content": gc_content,
    "entropy": shannon_entropy,
    "circular_propensity": circular_propensity,
    "gc_skew": gc_skew,
    "homopolymers": homopolymers
}


# =========================================================
# 2. STATISTICHE SU SHORT PER UNA FEATURE GENERICA
# =========================================================

def compute_feature_stats_from_short(short_file, feature_name):
    print(f"\nCaricamento dataset SHORT: {short_file}")
    print(f"Calcolo statistiche per feature: {feature_name}")

    df = pd.read_parquet(short_file)
    df = df[df["sequence"].notna()].copy()
    df = df[df["sequence"].str.len() > 10].copy()

    feature_fn = FEATURE_FUNCTIONS[feature_name]
    df[feature_name] = df["sequence"].apply(feature_fn)

    stats = {}

    for label in [0, 1]:
        subset = df[df["label"] == label][feature_name]
        prefix = "neg" if label == 0 else "pos"

        stats[f"min_{prefix}"] = subset.min()
        stats[f"mean_{prefix}"] = subset.mean()
        stats[f"max_{prefix}"] = subset.max()
        stats[f"std_{prefix}"] = subset.std()
        stats[f"q1_{prefix}"] = subset.quantile(0.25)
        stats[f"q3_{prefix}"] = subset.quantile(0.75)
        stats[f"p10_{prefix}"] = subset.quantile(0.10)
        stats[f"p90_{prefix}"] = subset.quantile(0.90)

        iqr = stats[f"q3_{prefix}"] - stats[f"q1_{prefix}"]
        stats[f"iqr_{prefix}"] = iqr

        stats[f"smart_min_iqr_{prefix}"] = stats[f"q1_{prefix}"] - 1.5 * iqr
        stats[f"smart_max_iqr_{prefix}"] = stats[f"q3_{prefix}"] + 1.5 * iqr

        stats[f"smart_min_pct_{prefix}"] = stats[f"p10_{prefix}"]
        stats[f"smart_max_pct_{prefix}"] = stats[f"p90_{prefix}"]

    print(f"\n--- STATISTICHE {feature_name.upper()} SHORT ---")
    for k, v in stats.items():
        print(f"{k}: {v:.6f}")

    return stats


def choose_feature_range(stats, mode="mean_std_pos", feature_name=None):
    if mode == "percentile_pos":
        feat_min = stats["smart_min_pct_pos"]
        feat_max = stats["smart_max_pct_pos"]

    elif mode == "iqr_pos":
        feat_min = stats["smart_min_iqr_pos"]
        feat_max = stats["smart_max_iqr_pos"]

    elif mode == "mean_std_pos":
        feat_min = stats["mean_pos"] - stats["std_pos"]
        feat_max = stats["mean_pos"] + stats["std_pos"]

    else:
        raise ValueError(f"Mode non supportato: {mode}")

    # clamp solo per feature naturalmente limitate
    if feature_name == "gc_content":
        feat_min = max(0.0, feat_min)
        feat_max = min(1.0, feat_max)

    elif feature_name == "homopolymers":
        feat_min = max(0.0, feat_min)

    if feat_min > feat_max:
        feat_min, feat_max = feat_max, feat_min

    return feat_min, feat_max


# =========================================================
# 3. RICERCA ANCORE GENERICA SU UNA FEATURE
# =========================================================

def find_biological_anchors_with_coords_by_feature(
    long_sequence,
    feature_name,
    feat_min,
    feat_max,
    init_window=100,
    step=20,
    min_anchor_len=150
):
    anchors_info = []
    seq_len = len(long_sequence)
    feature_fn = FEATURE_FUNCTIONS[feature_name]

    i = 0
    while i + init_window <= seq_len:
        current_start = i
        current_end = i + init_window

        base_seq = long_sequence[current_start:current_end]
        base_value = feature_fn(base_seq)

        if feat_min <= base_value <= feat_max:
            while current_end + step <= seq_len:
                test_end = current_end + step
                test_seq = long_sequence[current_start:test_end]
                test_value = feature_fn(test_seq)

                if feat_min <= test_value <= feat_max:
                    current_end = test_end
                else:
                    break

            anchor_seq = long_sequence[current_start:current_end]

            if len(anchor_seq) >= min_anchor_len:
                anchors_info.append({
                    "seq": anchor_seq,
                    "start": current_start,
                    "end": current_end,
                    "length": len(anchor_seq),
                    feature_name: feature_fn(anchor_seq),
                    "gc_content": gc_content(anchor_seq),
                    "entropy": shannon_entropy(anchor_seq),
                    "circular_propensity": circular_propensity(anchor_seq),
                    "gc_skew": gc_skew(anchor_seq),
                    "homopolymers": homopolymers(anchor_seq)
                })

            i = current_end
        else:
            i += step

    return anchors_info


# =========================================================
# 4. TEST DI UNA FEATURE
# =========================================================

def test_feature_anchor_split(
    short_file,
    long_file,
    model_file,
    feature_name,
    mode="mean_std_pos",
    init_window=100,
    step=20,
    min_anchor_len=150,
    n_test_seq=20
):
    print("\n" + "=" * 80)
    print(f"TEST FEATURE: {feature_name}")
    print("=" * 80)

    model = XGBClassifier()
    model.load_model(model_file)

    stats = compute_feature_stats_from_short(short_file, feature_name)
    feat_min, feat_max = choose_feature_range(stats, mode=mode, feature_name=feature_name)

    print(f"\n--- RANGE {feature_name.upper()} USATO PER CERCARE ANCORE ---")
    print(f"Modalità: {mode}")
    print(f"{feature_name.upper()}_MIN = {feat_min:.6f}")
    print(f"{feature_name.upper()}_MAX = {feat_max:.6f}")
    print(f"{feature_name.upper()}_MEAN_POS = {stats['mean_pos']:.6f}")
    print(f"{feature_name.upper()}_MEAN_NEG = {stats['mean_neg']:.6f}")

    print("\nCaricamento dataset LONG...")
    df = pd.read_parquet(long_file)

    total_anchors = 0
    total_pos_anchors = 0
    total_neg_anchors = 0
    seq_with_anchors_pos = 0
    seq_with_anchors_neg = 0

    print(f"\n--- TEST SU PRIME {n_test_seq} SEQUENZE ---")

    for idx, row in df.head(n_test_seq).iterrows():
        seq = row["sequence"]
        label = row["label"]

        anchors_data = find_biological_anchors_with_coords_by_feature(
            long_sequence=seq,
            feature_name=feature_name,
            feat_min=feat_min,
            feat_max=feat_max,
            init_window=init_window,
            step=step,
            min_anchor_len=min_anchor_len
        )

        print(f"\nSequenza {idx} (Reale: {'eccDNA' if label == 1 else 'Lineare'})")

        if not anchors_data:
            print("  Nessuna ancora trovata")
            continue

        print(f"  Ancore trovate: {len(anchors_data)}")

        total_anchors += len(anchors_data)

        if label == 1:
            total_pos_anchors += len(anchors_data)
            seq_with_anchors_pos += 1
        else:
            total_neg_anchors += len(anchors_data)
            seq_with_anchors_neg += 1

        for a in anchors_data:
            feats = extract_all_features(a["seq"])
            prob = model.predict_proba([feats])[0][1]

            print(
                f"  > Posizione [{a['start']}:{a['end']}] | "
                f"Lunghezza: {a['length']} bp | "
                f"{feature_name}: {a[feature_name]:.4f} | "
                f"GC: {a['gc_content']:.4f} | "
                f"Entropy: {a['entropy']:.4f} | "
                f"CircProp: {a['circular_propensity']:.4f} | "
                f"GC_skew: {a['gc_skew']:.4f} | "
                f"Homopol: {a['homopolymers']:.4f} | "
                f"Prob eccDNA: {prob:.4f}"
            )

    print(f"\n--- RIASSUNTO FEATURE: {feature_name} ---")
    print(f"Totale ancore: {total_anchors}")
    print(f"Ancore da sequenze eccDNA: {total_pos_anchors}")
    print(f"Ancore da sequenze lineari: {total_neg_anchors}")
    print(f"Sequenze eccDNA con almeno un'ancora: {seq_with_anchors_pos}")
    print(f"Sequenze lineari con almeno un'ancora: {seq_with_anchors_neg}")

    return {
        "feature": feature_name,
        "mode": mode,
        "feat_min": feat_min,
        "feat_max": feat_max,
        "total_anchors": total_anchors,
        "total_pos_anchors": total_pos_anchors,
        "total_neg_anchors": total_neg_anchors,
        "seq_with_anchors_pos": seq_with_anchors_pos,
        "seq_with_anchors_neg": seq_with_anchors_neg
    }


# =========================================================
# 5. MAIN: TEST TUTTE LE 5 FEATURE
# =========================================================

if __name__ == "__main__":
    SHORT_FILE = "dataset_atlas_short_hg19_clean.parquet"
    LONG_FILE = "dataset_atlas_long_hg19_clean.parquet"
    MODEL_FILE = "xgb_model_short.json"

    MODE = "mean_std_pos"   # "percentile_pos", "iqr_pos", "mean_std_pos"
    INIT_WINDOW = 100
    STEP = 20
    MIN_ANCHOR_LEN = 150
    N_TEST_SEQ = 20

    feature_list = [
        "gc_content",
        "entropy",
        "circular_propensity",
        "gc_skew",
        "homopolymers"
    ]

    summary_rows = []

    for feature_name in feature_list:
        summary = test_feature_anchor_split(
            short_file=SHORT_FILE,
            long_file=LONG_FILE,
            model_file=MODEL_FILE,
            feature_name=feature_name,
            mode=MODE,
            init_window=INIT_WINDOW,
            step=STEP,
            min_anchor_len=MIN_ANCHOR_LEN,
            n_test_seq=N_TEST_SEQ
        )
        summary_rows.append(summary)

    df_summary = pd.DataFrame(summary_rows)

    print("\n" + "=" * 80)
    print("--- CLASSIFICA FINALE FEATURE ---")
    print("=" * 80)

    df_summary["anchor_balance"] = df_summary["total_pos_anchors"] - df_summary["total_neg_anchors"]
    df_summary = df_summary.sort_values(
        by=["anchor_balance", "total_pos_anchors"],
        ascending=False
    )

    print(df_summary.to_string(index=False))
