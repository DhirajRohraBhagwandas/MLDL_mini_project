import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE
import tensorflow as tf

# -----------------------
# PAGE CONFIG
# -----------------------
st.set_page_config(page_title="Traffic Dashboard", layout="wide")

st.title("🚦 Traffic Accident Severity Prediction Dashboard")

# -----------------------
# TABS
# -----------------------
tab1, tab2, tab3 = st.tabs(["📊 Data", "🤖 Training", "🔮 Prediction"])

# =========================
# 📊 DATA TAB
# =========================
with tab1:
    uploaded_file = st.file_uploader("Upload Dataset", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("small_accidents.csv")

    st.dataframe(df.head())

# =========================
# PREPROCESS
# =========================
df = df[['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Weather_Condition', 'Severity']]
df = df.dropna()

le = LabelEncoder()
df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'])

X = df.drop('Severity', axis=1)
y = df['Severity'] - 1

scaler = StandardScaler()
X = scaler.fit_transform(X)

sm = SMOTE()
X, y = sm.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# =========================
# TRAINING TAB
# =========================
with tab2:

    if st.button("🚀 Train Models"):

        with st.spinner("Training models..."):

            progress = st.progress(0)

            models = {
                "Logistic Regression": LogisticRegression(max_iter=200),
                "Decision Tree": DecisionTreeClassifier(),
                "Random Forest": RandomForestClassifier(),
                "XGBoost": XGBClassifier(eval_metric='mlogloss')
            }

            results = {}
            total = len(models)

            for i, (name, model) in enumerate(models.items()):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
                results[name] = acc
                progress.progress((i + 1) / total)

            best_model = RandomForestClassifier()
            best_model.fit(X_train, y_train)
            st.session_state.model = best_model

        # -----------------------
        # ACCURACY GRAPH (ANIMATED)
        # -----------------------
        results_df = pd.DataFrame({
            "Model": list(results.keys()),
            "Accuracy": list(results.values())
        })

        fig = px.bar(results_df,
                     x="Model",
                     y="Accuracy",
                     color="Model",
                     title="Model Performance")

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------
        # CONFUSION MATRIX
        # -----------------------
        cm = confusion_matrix(y_test, best_model.predict(X_test))

        fig = px.imshow(cm,
                        text_auto=True,
                        color_continuous_scale="Blues",
                        title="Confusion Matrix")

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------
        # FEATURE IMPORTANCE
        # -----------------------
        features = ['Temperature', 'Humidity', 'Visibility', 'Weather']
        importances = best_model.feature_importances_

        fig = px.bar(x=importances,
                     y=features,
                     orientation='h',
                     title="Feature Importance")

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------
        # DEEP LEARNING GRAPH (SMOOTH CURVES)
        # -----------------------
        dl_model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(4, activation='softmax')
        ])

        dl_model.compile(optimizer='adam',
                         loss='sparse_categorical_crossentropy',
                         metrics=['accuracy'])

        history = dl_model.fit(X_train, y_train, epochs=5,
                               validation_data=(X_test, y_test), verbose=0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=history.history['accuracy'], mode='lines', name='Train'))
        fig.add_trace(go.Scatter(y=history.history['val_accuracy'], mode='lines', name='Validation'))

        fig.update_layout(title="Deep Learning Accuracy Curve")

        st.plotly_chart(fig, use_container_width=True)

# =========================
# PREDICTION TAB
# =========================
with tab3:

    col1, col2 = st.columns(2)

    with col1:
        temp = st.slider("Temperature", -10.0, 50.0)
        humidity = st.slider("Humidity", 0.0, 100.0)

    with col2:
        visibility = st.slider("Visibility", 0.0, 10.0)
        weather = st.slider("Weather", 0, 10)

    if st.button("Predict"):

        if "model" not in st.session_state:
            st.error("Train model first!")
        else:
            input_data = np.array([[temp, humidity, visibility, weather]])

            pred = st.session_state.model.predict(input_data)
            probs = st.session_state.model.predict_proba(input_data)

            # -----------------------
            # GAUGE (MAIN OUTPUT)
            # -----------------------
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=int(pred[0] + 1),
                title={'text': "Predicted Severity"},
                gauge={'axis': {'range': [1, 4]}}
            ))

            st.plotly_chart(fig, use_container_width=True)

            # -----------------------
            # PROBABILITY GRAPH
            # -----------------------
            prob_df = pd.DataFrame({
                "Severity": ["Low", "Medium", "High", "Very High"],
                "Probability": probs[0]
            })

            fig = px.bar(prob_df,
                         x="Severity",
                         y="Probability",
                         color="Probability",
                         title="Prediction Confidence")

            st.plotly_chart(fig, use_container_width=True)