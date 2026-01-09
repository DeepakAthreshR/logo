import os
import cv2
import numpy as np
import pandas as pd
import pickle
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy

# ==========================================
# CONFIGURATION
# ==========================================
# PATHS TO YOUR FOLDERS
REAL_DIR = r"data/output"          # ALL images here are REAL
FAKE_DIR = r"data/genLogoOutput"   # ALL images here are FAKE

OUTPUT_FILE = r"processed_data/ml_features.pkl"

def extract_features(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None: return None
        
        # Convert Colors
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        features = {
            'Mean_R': float(np.mean(r)/255.0), 'StdDev_R': float(np.std(r)/255.0),
            'Mean_G': float(np.mean(g)/255.0), 'StdDev_G': float(np.std(g)/255.0),
            'Mean_B': float(np.mean(b)/255.0), 'StdDev_B': float(np.std(b)/255.0),
        }

        hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
        l_channel = hls[:, :, 1]
        features['Mean_L'] = float(np.mean(l_channel)/255.0)
        features['StdDev_L'] = float(np.std(l_channel)/255.0)

        features['Entropy'] = float(shannon_entropy(gray))
        edges = cv2.Canny(gray, 100, 200)
        features['Edge_Density'] = float(np.sum(edges > 0) / edges.size)

        glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
        features['Uniformity_StdDev'] = float(graycoprops(glcm, 'homogeneity')[0, 0])

        return features
    except Exception:
        return None

def process_folder(folder_path, label_value, label_name):
    """
    Scans a folder. 
    label_value = 0 (Real) or 1 (Fake).
    """
    print(f"[DEBUG] Scanning {label_name} folder: {os.path.abspath(folder_path)}")
    folder_data = []
    
    if not os.path.exists(folder_path):
        print(f"[ERROR] Folder not found: {folder_path}")
        return []

    # Walk through all subfolders (brands)
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                full_path = os.path.join(root, file)
                
                # The folder name immediately containing the image is the Brand
                brand_name = os.path.basename(root)
                
                # Extract features
                feats = extract_features(full_path)
                
                if feats:
                    feats['label'] = label_value      # 0 or 1
                    feats['brand'] = brand_name       # e.g. "Adidas"
                    feats['filename'] = file          # e.g. "000001.jpg"
                    feats['folder_source'] = label_name 
                    folder_data.append(feats)
    
    print(f"[INFO] Found {len(folder_data)} images in {label_name} folder.")
    return folder_data

def run_step():
    print("STEP 1: Data Preprocessing (Separate Folders Mode)")
    
    all_data = []

    # 1. Process REAL (data/output) -> Label 0
    real_data = process_folder(REAL_DIR, 0, "REAL")
    all_data.extend(real_data)

    # 2. Process FAKE (data/genLogoOutput) -> Label 1
    fake_data = process_folder(FAKE_DIR, 1, "FAKE")
    all_data.extend(fake_data)

    # Finish Up
    df = pd.DataFrame(all_data)
    
    if df.empty:
        print("[ERROR] No data processed. Check folder paths.")
        return

    real_count = len(df[df['label'] == 0])
    fake_count = len(df[df['label'] == 1])
    
    print("-" * 30)
    print(f"[INFO] Total Processed: {len(df)}")
    print(f"[INFO] Class Balance: Real={real_count}, Fake={fake_count}")
    print("-" * 30)
    
    if real_count == 0:
        print("[CRITICAL] Found 0 Real images. Check 'data/output' folder!")
    if fake_count == 0:
        print("[CRITICAL] Found 0 Fake images. Check 'data/genLogoOutput' folder!")

    # Save as Dictionary of Lists (Best format for mixed data)
    save_data = df.to_dict(orient='list')
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(save_data, f)

    print(f"[SUCCESS] Features saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    run_step()