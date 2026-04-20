import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.metrics import accuracy_score, r2_score

# CLASSIFICATION
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# REGRESSION
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

mlflow.set_tracking_uri(f"file:///{BASE_DIR}/mlruns")

# load data
def load_data():
    train_df = pd.read_csv("artifacts/train_processed.csv")
    test_df  = pd.read_csv("artifacts/test_processed.csv")

    return train_df, test_df


# load config
def load_config():
    return joblib.load("artifacts/preprocess_config.pkl")


#build processor
def build_preprocessor(config):
    categorical_features = config["categorical_features"]
    numerical_features   = config["numerical_features"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ])

    return preprocessor


#train
def train():

    os.makedirs("artifacts", exist_ok=True)

    #load
    train_df, test_df = load_data()
    config = load_config()

    #split 
    X_train = train_df.drop(["placement_status", "salary_package_lpa"], axis=1)
    y_class_train = train_df["placement_status"]
    y_reg_train   = train_df["salary_package_lpa"]

    X_test = test_df.drop(["placement_status", "salary_package_lpa"], axis=1)
    y_class_test = test_df["placement_status"]
    y_reg_test   = test_df["salary_package_lpa"]

    preprocessor = build_preprocessor(config)

    #model list
    clf_models = {
        "logreg": LogisticRegression(max_iter=1000),
        "rf_clf": RandomForestClassifier(),
        "svc": SVC()
    }

    reg_models = {
        "rf_reg": RandomForestRegressor(),
        "xgb": XGBRegressor(),
        "lgbm": LGBMRegressor()
    }

    best_clf_model = None
    best_clf_score = -float("inf")
    best_clf_name  = ""

    best_reg_model = None
    best_reg_score = -float("inf")
    best_reg_name  = ""

    #train classification
    for name, model in clf_models.items():
        with mlflow.start_run(run_name=f"clf_{name}"):

            pipe = Pipeline([
                ("preprocess", preprocessor),
                ("model", model)
            ])

            pipe.fit(X_train, y_class_train)
            y_pred = pipe.predict(X_test)

            acc = accuracy_score(y_class_test, y_pred)

            mlflow.log_param("model", name)
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(pipe, "model")

            print(f"[CLF] {name} -> Accuracy: {acc:.4f}")

            if acc > best_clf_score:
                best_clf_score = acc
                best_clf_model = pipe
                best_clf_name  = name

    # train regression
    for name, model in reg_models.items():
        with mlflow.start_run(run_name=f"reg_{name}"):

            pipe = Pipeline([
                ("preprocess", preprocessor),
                ("model", model)
            ])

            pipe.fit(X_train, y_reg_train)
            y_pred = pipe.predict(X_test)

            r2 = r2_score(y_reg_test, y_pred)

            mlflow.log_param("model", name)
            mlflow.log_metric("r2_score", r2)
            mlflow.sklearn.log_model(pipe, "model")

            print(f"[REG] {name} -> R2: {r2:.4f}")

            if r2 > best_reg_score:
                best_reg_score = r2
                best_reg_model = pipe
                best_reg_name  = name

    #save best models
    joblib.dump(best_clf_model, "artifacts/best_clf_model.pkl")
    joblib.dump(best_reg_model, "artifacts/best_reg_model.pkl")

    print("\nBEST MODELS\n ")
    print(f"Best Classification: {best_clf_name} ({best_clf_score:.4f})\n")
    print(f"Best Regression: {best_reg_name} ({best_reg_score:.4f})\n")



if __name__ == "__main__":
    train()