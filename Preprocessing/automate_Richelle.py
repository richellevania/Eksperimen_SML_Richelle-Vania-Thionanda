# preprocessing/automate_Richelle_Vania_Thionanda.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer 
import joblib
import os
import sys
import logging
import argparse

# --- KONFIGURASI LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# --- PATH DEFAULT ---
DEFAULT_RAW_PATH = "../breastcancer_raw.csv" 
DEFAULT_PROCESSED_DIR = "breastcancer_preprocessing"

def preprocess_breastcancer(raw_data_path: str = DEFAULT_RAW_PATH, 
                            processed_data_dir: str = DEFAULT_PROCESSED_DIR):
    """
    Preprocessing otomatis untuk dataset Breast Cancer Wisconsin (Diagnostic).
    """

    logging.info(f"Memulai preprocessing dari: {raw_data_path}")

    # 1. Load Data
    if not os.path.isfile(raw_data_path):
        alt_path = os.path.join(os.path.dirname(__file__), '..', os.path.basename(raw_data_path))
        if os.path.isfile(alt_path):
            raw_data_path = alt_path
        else:
            logging.error(f"File tidak ditemukan di {raw_data_path}")
            sys.exit(1)
            
    df = pd.read_csv(raw_data_path)
    logging.info(f"Data mentah dimuat: {df.shape[0]} baris, {df.shape[1]} kolom.")

    # 2. Bersihkan kolom tidak relevan
    df = df.drop(columns=['id'], errors='ignore')
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    logging.info("Kolom 'id' dan 'Unnamed' dihapus.")

    # 3. Encode Target
    if 'diagnosis' not in df.columns:
        logging.error("Kolom 'diagnosis' tidak ditemukan.")
        sys.exit(1)
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    # 4. Pisahkan fitur dan target
    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    feature_columns = X.columns

    # 5. Imputasi missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=feature_columns)
    logging.info("Missing values diimputasi dengan median.")

    # 6. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logging.info(f"Data dibagi: X_train={X_train.shape}, X_test={X_test.shape}")

    # 7. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logging.info("Penskalaan fitur selesai.")

    # 8. Kembalikan ke DataFrame
    X_train = pd.DataFrame(X_train_scaled, columns=feature_columns)
    X_test = pd.DataFrame(X_test_scaled, columns=feature_columns)

    # 9. Simpan hasil preprocessing
    os.makedirs(processed_data_dir, exist_ok=True)
    X_train.to_csv(os.path.join(processed_data_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(processed_data_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(processed_data_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(processed_data_dir, "y_test.csv"), index=False)

    # 10. Simpan scaler & imputer
    joblib.dump(imputer, os.path.join(processed_data_dir, "imputer.pkl"))
    joblib.dump(scaler, os.path.join(processed_data_dir, "scaler.pkl"))
    logging.info(f"Model scaler dan imputer disimpan ke {processed_data_dir}")

    logging.info(f"✅ Preprocessing selesai. Data siap dilatih disimpan di folder: {processed_data_dir}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated preprocessing Breast Cancer Dataset")
    parser.add_argument("--raw", type=str, default=DEFAULT_RAW_PATH, help="Path ke dataset mentah")
    parser.add_argument("--outdir", type=str, default=DEFAULT_PROCESSED_DIR, help="Folder output hasil preprocessing")
    args = parser.parse_args()

    preprocess_breastcancer(args.raw, args.outdir)
