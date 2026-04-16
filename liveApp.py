import streamlit as st
import requests
import numpy as np
import pickle
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
import time

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open("model.pkl", "rb"))

# =========================
# API KEY
# =========================
API_KEY = "fc0877175a3644acdc4e31394d30d34f"

st.set_page_config(layout="wide")
st.title("🌍 Real-Time Traffic Accident Severity Dashboard")

# =========================
# TABS
# =========================
tab1, tab2 = st.tabs(["🌦️ Live Data", "🔮 Prediction"])

# =========================
# TAB 1: LIVE WEATHER
# =========================
with tab1:

    city = st.text_input("Enter City Name", "Mumbai")

    if st.button("Get Live Data"):

        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()

            temp = data['main']['temp']
            humidity = data['main']['humidity']
            visibility = data.get('visibility', 10000) / 1000
            weather_main = data['weather'][0]['main']

            weather_map = {
                "Clear": 0,
                "Clouds": 1,
                "Rain": 2,
                "Fog": 3,
                "Mist": 3,
                "Snow": 4
            }

            weather = weather_map.get(weather_main, 0)

            st.session_state.input_data = [temp, humidity, visibility, weather]

            st.subheader("🌦️ Live Weather Data")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Temperature", f"{temp} °C")
            col2.metric("Humidity", f"{humidity} %")
            col3.metric("Visibility", f"{visibility} km")
            col4.metric("Condition", weather_main)

        else:
            st.error("City not found")

# =========================
# TAB 2: PREDICTION
# =========================
with tab2:

    if "input_data" not in st.session_state:
        st.warning("⚠️ Fetch live data first")
    else:

        if st.button("🚀 Predict Severity"):

            input_data = np.array([st.session_state.input_data])

            pred = model.predict(input_data)
            probs = model.predict_proba(input_data)

            # -----------------------
            # ANIMATED GAUGE
            # -----------------------
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=int(pred[0] + 1),
                title={'text': "Predicted Severity"},
                gauge={
                    'axis': {'range': [1, 4]},
                    'bar': {'color': "red"}
                }
            ))

            fig.update_layout(transition_duration=800)

            st.plotly_chart(fig, use_container_width=True)

            # -----------------------
            # PROBABILITY BAR (ANIMATED)
            # -----------------------
            labels = ["Low", "Medium", "High", "Very High"]

            prob_df = pd.DataFrame({
                "Severity": labels,
                "Probability": probs[0]
            })

            fig2 = px.bar(
                prob_df,
                x="Severity",
                y="Probability",
                color="Probability",
                title="Prediction Confidence",
                text_auto=True
            )

            fig2.update_layout(transition_duration=800)

            st.plotly_chart(fig2, use_container_width=True)

            # -----------------------
            # LIVE ANIMATION GRAPH
            # -----------------------
            st.subheader("📊 Live Risk Trend")

            placeholder = st.empty()

            for i in range(5):
                fig3 = go.Figure()

                fig3.add_trace(go.Scatter(
                    y=np.random.rand(10),
                    mode='lines',
                    name='Risk Trend'
                ))

                fig3.update_layout(
                    title="Simulated Real-Time Risk",
                    transition_duration=500
                )

                placeholder.plotly_chart(fig3, use_container_width=True)
                time.sleep(0.5)