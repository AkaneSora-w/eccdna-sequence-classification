import pandas as pd

# =========================================================
# CONFIG
# =========================================================

TAUS = [1, 2, 3, 4, 5]

SHORT_FILE = "dataset_short_with_30_features.parquet"
LONG_FILE = "dataset_long_with_30_features.parquet"

SAVE_CSV = True   # salva anche i csv con le statistiche
TOP_N = None      # metti ad es. 10 se vuoi vedere solo le top 10 per differenza

# =========================================================
# FEATURE LIST
# =========================================================

BASE_FEATURES = [
    "entropy",
    "gc_content",
    "gc_skew",
    "homopolymers",
    "circular_propensity"
]

MI_FEATURES = [f"mi_tau{tau}" for tau in TAUS]

RMI_FEATURES = []
for tau in TAUS:
    for base in "ACGT":
        RMI_FEATURES.append(f"rmi_{base}_tau{tau}")

ALL_FEATURES = BASE_FEATURES + MI_FEATURES + RMI_FEATURES

# =========================================================
# FUNZIONE DI VISUALIZZAZIONE
# =========================================================

def show_stats(parquet_file, dataset_name):
    print("\n" + "=" * 50)
    print(f"DATASET: {dataset_name}")
    print("=" * 50)

    df = pd.read_parquet(parquet_file)

    missing = [c for c in ALL_FEATURES + ["label"] if c not in df.columns]
    if missing:
        print(f"ERRORE: nel file {parquet_file} mancano queste colonne:")
        print(missing)
        return

    stats = df.groupby("label")[ALL_FEATURES].mean().T
    stats.columns = ["label_0", "label_1"]
    stats["diff"] = stats["label_1"] - stats["label_0"]
    stats["abs_diff"] = stats["diff"].abs()
    stats = stats.sort_values("abs_diff", ascending=False)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.6f}")

    print(f"\nNumero totale feature trovate: {len(ALL_FEATURES)}")

    print("\n--- FEATURE ORIGINALI ---")
    print(stats.loc[[f for f in stats.index if f in BASE_FEATURES]])

    print("\n--- FEATURE MI ---")
    print(stats.loc[[f for f in stats.index if f in MI_FEATURES]])

    print("\n--- FEATURE rMI ---")
    rmi_stats = stats.loc[[f for f in stats.index if f in RMI_FEATURES]]
    if TOP_N is not None:
        print(rmi_stats.head(TOP_N))
    else:
        print(rmi_stats)

    print("\n--- TUTTE LE FEATURE ORDINATE PER DIFFERENZA ASSOLUTA ---")
    if TOP_N is not None:
        print(stats.head(TOP_N))
    else:
        print(stats)

    if SAVE_CSV:
        out_csv = f"stats_{dataset_name.lower()}_30_features.csv"
        stats.to_csv(out_csv)
        print(f"\nCSV salvato in: {out_csv}")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    show_stats(SHORT_FILE, "SHORT")
    show_stats(LONG_FILE, "LONG")
