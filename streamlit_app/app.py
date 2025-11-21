import streamlit as st
import requests

API_URL = "http://api:8000/predict"   # nom du service docker-compose

st.title("💶 Prédiction de capacité d’emprunt")

st.write("Veuillez remplir les informations ci-dessous pour obtenir une prédiction.")

# Champs du formulaire
age = st.number_input("Âge", 18, 99)
taille = st.number_input("Taille (cm)", 140.0, 220.0)
poids = st.number_input("Poids (kg)", 40.0, 200.0)
sexe = st.selectbox("Sexe", ["H", "F"])
sport_licence = st.selectbox("Sport licencié", ["oui", "non"])
niveau_etude = st.selectbox("Niveau d’étude", ["bac", "bac+2", "bac+3", "master", "doctorat"])
region = st.text_input("Région")
smoker = st.selectbox("Fumeur", ["oui", "non"])
nationalite_francaise = st.selectbox("Nationalité française", ["oui", "non"])
revenu_estime_mois = st.number_input("Revenu estimé mensuel (€)", 0.0, 20000.0)

if st.button("Prédire"):
    payload = {
        "age": age,
        "taille": taille,
        "poids": poids,
        "sexe": sexe,
        "sport_licence": sport_licence,
        "niveau_etude": niveau_etude,
        "region": region,
        "smoker": smoker,
        "nationalité_francaise": nationalite_francaise,  # ACCENT IMPORTANT !
        "revenu_estime_mois": revenu_estime_mois
    }

    try:
        response = requests.post(API_URL, json=payload)
        result = response.json()

        st.success(f"💰 Montant estimé du prêt : **{result['montant_pret']:.2f} €**")

    except Exception as e:
        st.error(f"Erreur lors de la requête : {e}")
