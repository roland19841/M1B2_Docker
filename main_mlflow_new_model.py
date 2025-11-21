import os
import mlflow
import mlflow.keras
import mlflow.sklearn

import pandas as pd
import joblib
import matplotlib.pyplot as plt
from os.path import join, abspath

from modules.preprocess import preprocessing, split
from modules.evaluate import evaluate_performance
from modules.print_draw import draw_loss
from models.models import create_nn_model, train_model, model_predict


# ============================================================
# 1. Configuration MLflow en LOCAL (SQLite)
# ============================================================

tracking_db = f"sqlite:///{abspath('mlflow.db')}"
mlflow.set_tracking_uri(tracking_db)
mlflow.set_registry_uri(tracking_db)

mlflow.set_experiment("pret_prediction_experiment")


# ============================================================
# 2. Chargement des données & preprocessing
# ============================================================

df_new = pd.read_csv(join("data", "df_new.csv"))
preprocessor = joblib.load(join("models", "preprocessor.pkl"))

X, y, _ = preprocessing(df_new)
X_train, X_test, y_train, y_test = split(X, y)


# ============================================================
# 3. Début du Run MLflow — Modèle NEW
# ============================================================

with mlflow.start_run(run_name="NEW_MODEL_df_new"):

    mlflow.log_params({
        "model_type": "neural_network_new",
        "epochs": 50,
        "batch_size": 32,
        "input_dim": X_train.shape[1],
        "data_version": "df_new"
    })

    # ---------------------------
    # 4. Entraînement du modèle
    # ---------------------------
    model = create_nn_model(X_train.shape[1])
    model, history = train_model(
        model,
        X_train,
        y_train,
        X_val=X_test,
        y_val=y_test,
        epochs=50,
        batch_size=32
    )

    # ---------------------------
    # 5. Evaluation TRAIN
    # ---------------------------
    y_pred_train = model_predict(model, X_train)
    perf_train = evaluate_performance(y_train, y_pred_train)

    mlflow.log_metrics({
        "train_mse": perf_train["MSE"],
        "train_mae": perf_train["MAE"],
        "train_r2": perf_train["R²"]
    })

    # ---------------------------
    # 6. Evaluation TEST
    # ---------------------------
    y_pred_test = model_predict(model, X_test)
    perf_test = evaluate_performance(y_test, y_pred_test)

    mlflow.log_metrics({
        "test_mse": perf_test["MSE"],
        "test_mae": perf_test["MAE"],
        "test_r2": perf_test["R²"]
    })

    # ---------------------------
    # 7. Log du modèle
    # ---------------------------
    mlflow.keras.log_model(model, artifact_path="new_nn_model")
    mlflow.sklearn.log_model(preprocessor, artifact_path="preprocessor")

    # ---------------------------
    # 8. Courbe de perte
    # ---------------------------
    fig = draw_loss(history)
    fig.savefig("loss_curve_new.png")
    mlflow.log_artifact("loss_curve_new.png")
    plt.close(fig)

    # ---------------------------
    # 9. Sauvegarde locale rapide
    # ---------------------------
    joblib.dump(model, join("models", "model_NEW.pkl"))

print("✔ Nouveau modèle entraîné & loggé dans MLflow (local) !")
