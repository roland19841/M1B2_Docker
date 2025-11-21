import joblib
import os

def test_model_files_exist():
    assert os.path.exists("models/preprocessor.pkl")
    assert os.path.exists("models/model_NEW.pkl")

def test_model_loading():
    preprocessor = joblib.load("models/preprocessor.pkl")
    model = joblib.load("models/model_NEW.pkl")

    assert preprocessor is not None
    assert model is not None
