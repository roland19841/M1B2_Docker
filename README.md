# 📘 Prédiction du montant de prêt — Nouveau modèle vs Ancien modèle

Ce projet vise à évaluer les performances de l'ancien modèle prédictif sur les nouvelles données (`df_new.csv`), puis à entraîner un nouveau modèle plus performant et comparer les deux via MLflow.

---

## 🎯 Objectifs du projet

- Charger et tester **l’ancien modèle (`model_OLD.pkl`)** sur les nouvelles données.  
- Entraîner un **nouveau réseau de neurones** basé sur ces mêmes données.  
- Comparer les performances :  
  - **MSE** (Mean Squared Error)  
  - **MAE** (Mean Absolute Error)  
  - **R²** (Coefficient de détermination)  
- Générer et enregistrer dans MLflow la **courbe de loss du nouveau modèle**.  
- Suivre et gérer toutes les expériences dans **MLflow**.

---

## 📂 Structure du projet
.
├── data/
│   └── df_new.csv
│
├── models/
│   ├── model_OLD.pkl
│   ├── model_NEW.pkl
│   └── preprocessor.pkl
│
├── modules/
│   ├── preprocess.py
│   ├── evaluate.py
│   └── print_draw.py
│
├── main_mlflow_new_model.py
├── main_mlflow_old_model.py
├── requirements.txt
└── README.md


---

## 🚀 Lancer MLflow

Dans un terminal :

```bash
mlflow ui --port 5000
```

## ▶️ Exécuter les scripts
### 1️⃣ Évaluer l’ancien modèle sur df_new
python main_mlflow_old_model.py

### 2️⃣ Entraîner le nouveau modèle
python main_mlflow_new_model.py

## 📊 Suivi MLflow

Pour chaque run, MLflow enregistre :

- MSE
- MAE
- R²
- Paramètres du modèle
- Modèle sauvegardé
- Preprocessor utilisé
- Courbe de loss (loss_curve_new.png)

## 🧰 Technologies utilisées

- Python 3.11
- TensorFlow / Keras
- Scikit-Learn
- MLflow
- Pandas
- NumPy
- Matplotlib

## 👤 Auteur

Projet réalisé dans le cadre du module OPCO-ATLAS — Machine Learning.