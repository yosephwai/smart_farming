import streamlit as st
import pickle
import pandas as pd

# load model
model = pickle.load(open("model/model.pkl", "rb"))

st.title("Smart Farming AI")

# input user
soil = st.slider("Soil Moisture", 0, 100)
temp = st.slider("Temperature", 20, 40)
hum = st.slider("Humidity", 40, 100)

# prediksi
if st.button("Cek"):
    data = pd.DataFrame([[soil, temp, hum]], columns=['soil_moisture','temperature','humidity'])
    hasil = model.predict(data)

    if hasil[0] == 1:
        st.error("Tanaman butuh air!")
    else:
        st.success("Tanaman aman")