import os
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

"""
Step 2 – Preprocessing (SESUI EDA)
- Split 2 target
- Pisahkan X dan y
- Identifikasi fitur numerik & kategorikal
- Split data
- Simpan metadata (bukan encoder lagi, karena nanti pakai Pipeline)
"""

# =========================
# PREPROCESS (CORE)
# =========================
def preprocess():

    os.makedirs("artifacts", exist_ok=True)

    #load data hasil ingestion
    df = pd.read_csv("ingested/B.csv")

    #split target
    y_class = df["placement_status"]   
    y_reg   = df["salary_package_lpa"]     

    X = df.drop(["placement_status", "salary_package_lpa"], axis=1)

    
    categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()
    numerical_features   = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # train-test split
    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_class,
        y_reg,
        test_size=0.2,
        random_state=42
    )

    #save metadata
    preprocess_config = {
        "categorical_features": categorical_features,
        "numerical_features": numerical_features
    }

    joblib.dump(preprocess_config, "artifacts/preprocess_config.pkl")

    #combine
    train_processed = pd.concat([
        X_train.reset_index(drop=True),
        y_class_train.reset_index(drop=True),
        y_reg_train.reset_index(drop=True)
    ], axis=1)

    test_processed = pd.concat([
        X_test.reset_index(drop=True),
        y_class_test.reset_index(drop=True),
        y_reg_test.reset_index(drop=True)
    ], axis=1)

    print("Preprocessing done. Config saved.")
    
    train_processed.to_csv("artifacts/train_processed.csv", index=False)
    test_processed.to_csv("artifacts/test_processed.csv", index=False)
    return train_processed, test_processed



if __name__ == "__main__":
    preprocess()