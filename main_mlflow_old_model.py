import os
import mlflow
import mlflow.pyfunc
import mlflow.sklearn

import pandas as pd
import joblib
from os.path import join, abspath

from modules.evaluate import evaluate_performance


# =====================================================
# Custom Wrapper pour enregistrer le modèle OLD
# =====================================================
class OldModelWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model_path"])

    def predict(self, context, model_input):
        return self.model.predict(model_input)


# =====================================================
# 1. Configuration MLflow en LOCAL (SQLite)
# =====================================================

tracking_db = f"sqlite:///{abspath('mlflow.db')}"
mlflow.set_tracking_uri(tracking_db)
mlflow.set_registry_uri(tracking_db)

mlflow.set_experiment("pret_prediction_experiment")


# =====================================================
# 2. Chargement données + modèle OLD
# =====================================================

df_new = pd.read_csv(join("data", "df_new.csv"))
preprocessor = joblib.load(join("models", "preprocessor.pkl"))

old_model_path = join("models", "model_OLD.pkl")
old_model = joblib.load(old_model_path)

X = df_new.drop(columns=["nom", "prenom", "montant_pret"])
y = df_new["montant_pret"]

X_processed = preprocessor.transform(X)


# =====================================================
# 3. Run MLflow — OLD MODEL
# =====================================================

with mlflow.start_run(run_name="OLD_MODEL_df_new"):

    mlflow.log_params({
        "model_type": "old_nn",
        "data_version": "df_new"
    })

    # ----- Évaluation -----
    y_pred = old_model.predict(X_processed).flatten()
    perf = evaluate_performance(y, y_pred)

    mlflow.log_metrics({
        "test_mse": perf["MSE"],
        "test_mae": perf["MAE"],
        "test_r2": perf["R²"]
    })

    # ----- Log du modèle OLD -----
    mlflow.pyfunc.log_model(
        artifact_path="old_nn_model",
        python_model=OldModelWrapper(),
        artifacts={"model_path": old_model_path}
    )

print("✔ OLD model évalué & loggé (MLflow local) !")

