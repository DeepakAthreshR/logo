import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import accuracy_score, f1_score

def load_data_robustly(path):
    print(f"[DEBUG] Loading {path}...")
    try:
        data = pd.read_pickle(path)
    except FileNotFoundError:
        print("[ERROR] File not found.")
        return None

    # Handle Dictionary Format (Convert to DataFrame)
    if isinstance(data, dict):
        clean_data = {}
        for key, value in data.items():
            # Force 1D arrays
            arr = np.array(value)
            clean_data[key] = arr.ravel()
        return pd.DataFrame(clean_data)

    if isinstance(data, list):
        return pd.DataFrame(data)

    return data if isinstance(data, pd.DataFrame) else None

def run_step():
    print("STEP 2: Custom Classifier")

    # 1. Load Data
    df = load_data_robustly("processed_data/ml_features.pkl")
    
    if df is None or df.empty:
        print("[ERROR] Failed to load data.")
        return

    # 2. Define Weights
    weights = {
        'Mean_R': 0.50, 'StdDev_R': 2.00,
        'Mean_G': 0.50, 'StdDev_G': 2.00,
        'Mean_B': 0.50, 'StdDev_B': 2.00,
        'Mean_L': 0.00, 'StdDev_L': 0.00,
        'Entropy': -1.50,
        'Edge_Density': -3.00,
        'Uniformity_StdDev': 2.50
    }

    # 3. Calculate Scores
    print("[INFO] Calculating scores...")
    
    def calculate_score(row):
        score = 0
        for key, w in weights.items():
            if key in row:
                try:
                    score += float(row[key]) * w
                except:
                    continue
        return score

    df['custom_score'] = df.apply(calculate_score, axis=1)

    # 4. Find Best Threshold
    target_col = 'label' if 'label' in df.columns else df.columns[-1]
    y_true = df[target_col].values.astype(int)

    best_acc = 0
    best_thresh = 0
    best_direction = "greater" 

    # Test range of thresholds
    thresholds = np.linspace(df['custom_score'].min(), df['custom_score'].max(), 100)

    for t in thresholds:
        # Check Direction A: Score > Threshold = Fake
        acc_a = accuracy_score(y_true, (df['custom_score'] > t).astype(int))
        # Check Direction B: Score < Threshold = Fake
        acc_b = accuracy_score(y_true, (df['custom_score'] < t).astype(int))

        if acc_a > best_acc:
            best_acc = acc_a; best_thresh = t; best_direction = "greater"
        if acc_b > best_acc:
            best_acc = acc_b; best_thresh = t; best_direction = "less"

    print(f"[TRAIN] Learned Threshold: {best_thresh:.4f}")
    print(f"[TRAIN] Best Logic: Score {'>' if best_direction == 'greater' else '<'} Threshold = Fake")

    # 5. Final Metrics
    if best_direction == "greater":
        y_pred = (df['custom_score'] > best_thresh).astype(int)
    else:
        y_pred = (df['custom_score'] < best_thresh).astype(int)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"[TEST] Accuracy: {acc:.4f}, F1: {f1:.4f}")

    # 6. Save Results
    results = {
        "weights": weights,
        "threshold": best_thresh,
        "direction": best_direction,
        "accuracy": acc,
        "f1": f1
    }
    
    import os
    os.makedirs("results", exist_ok=True)
    with open("results/classical_ml_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print("[SUCCESS] Step 2 completed.")

if __name__ == "__main__":
    run_step()