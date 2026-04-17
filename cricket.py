import streamlit as st
import pickle
import numpy as np

with open("cricket_model.pkl","rb") as file:
    model = pickle.load(file)

with open("team1_encoder.pkl","rb") as file:
    team1_encoder = pickle.load(file)

with open("team2_encoder.pkl","rb") as file:
    team2_encoder = pickle.load(file)

with open("winner_encoder.pkl","rb") as file:
    winner_encoder = pickle.load(file)

def model_predict(team1, team2):

    team1_encoded = team1_encoder.transform([team1])[0]
    team2_encoded = team2_encoder.transform([team2])[0]

    prediction = model.predict([[team1_encoded, team2_encoded]])

    predicted_winner = winner_encoder.inverse_transform(prediction)[0]

    return predicted_winner

st.title("🏏 Cricket Match Winner Predictor")

team1 = st.selectbox("Select Team 1", team1_encoder.classes_)
team2 = st.selectbox("Select Team 2", team2_encoder.classes_)

if st.button("Predict Winner"):
    if team1 == team2:
        st.warning("⚠️ Please select different teams")
    else:
        result = model_predict(team1, team2)
        st.success(f"🏆 Predicted Winner: {result}")