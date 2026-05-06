import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl", "rb"))

st.title("💼 HR Attrition Prediction")

age = st.slider("Age", 18, 60, 30)
income = st.number_input("Monthly Income", 1000, 10000, 4000)
years = st.slider("Years at Company", 0, 20, 5)
distance = st.slider("Distance from Home", 1, 20, 5)

if st.button("Predict"):
    data = np.array([[age, income, years, distance]])
    pred = model.predict(data)

    if pred[0] == 1:
        st.error("Employee likely to leave")
    else:
        st.success("Employee likely to stay")
