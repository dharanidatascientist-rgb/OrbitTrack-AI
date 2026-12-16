import streamlit as st
import pandas as pd
import numpy as np


def get_response(question, test, metrics, health, fm):

    question = question.lower().strip()

    row = test.iloc[-1]

    alerts = test[test["Isolation Forest"] == 1]

    risk = row["risk"]

    # Greetings
    if question in ["hi", "hello", "hey"]:

        return """
Hello! I am OrbitTrack AI Assistant.

I can help you understand:

- Satellite health
- Telemetry readings
- Anomaly detection
- Failure prediction
- Root cause analysis
- Machine learning performance
- Satellite tracking
"""

    # Model performance
    elif any(word in question for word in [
        "accuracy", "model", "algorithm",
        "precision", "recall", "f1"
    ]):

        if metrics.empty:

            return "Model evaluation requires labelled anomaly data."

        best = metrics.sort_values(
            "F1", ascending=False
        ).iloc[0]

        return f"""
### Machine Learning Performance

- Best model by F1 score: **{best['Model']}**
- Accuracy: **{best['Accuracy']:.2%}**
- Precision: **{best['Precision']:.2%}**
- Recall: **{best['Recall']:.2%}**
- F1 Score: **{best['F1']:.2%}**

These results are calculated from the held-out test dataset.
"""

    # Failure prediction
    elif any(word in question for word in [
        "failure", "risk", "predict"
    ]):

        if pd.isna(risk):

            return """
Failure prediction is currently unavailable.

A dataset containing binary failure_event labels
is required to train the predictive failure model.
"""

        if risk >= 0.7:

            level = "High"

        elif risk >= 0.3:

            level = "Medium"

        else:

            level = "Low"

        return f"""
### Predictive Failure Analysis

- Failure model score: **{risk:.2%}**
- Risk category: **{level}**
- Prediction horizon: Next 10 readings

This is an experimental, uncalibrated model score,
not a verified probability of spacecraft failure.
"""

    # Root cause
    elif any(word in question for word in [
        "root cause", "reason", "why",
        "contributor", "cause"
    ]):

        return f"""
### Root Cause Analysis

- Largest sensor deviation: **{row['contributor']}**
- Standardized deviation: **{row['deviation']:.2f}**
- Anomaly severity: **{row['severity']}**

The highlighted sensor differs most from the
normal training baseline.

This is a statistical explanation, not a
confirmed physical root cause.
"""

    # Temperature
    elif "temperature" in question:

        return f"""
### Thermal Monitoring

- Latest temperature: **{row['temperature']:.2f} °C**
- Overall anomaly severity: **{row['severity']}**

Compare the reading with the satellite's
documented thermal operating limits.
"""

    # Battery
    elif "battery" in question:

        return f"""
### Battery Monitoring

- Latest battery level: **{row['battery']:.2f}%**
- Bus voltage: **{row['voltage']:.2f} V**

Review battery trends and mission-specific
operating limits before determining battery health.
"""

    # Voltage
    elif "voltage" in question:

        return f"""
### Voltage Monitoring

- Latest voltage: **{row['voltage']:.2f} V**
- Power consumption: **{row['power']:.2f} W**
"""

    # Power
    elif "power" in question:

        return f"""
### Power System

- Power consumption: **{row['power']:.2f} W**
- Battery level: **{row['battery']:.2f}%**
- Bus voltage: **{row['voltage']:.2f} V**
"""

    # Communication
    elif any(word in question for word in [
        "signal", "communication"
    ]):

        return f"""
### Communication System

- Signal strength: **{row['signal']:.2f} dBm**

Review historical signal trends to identify
unexpected communication degradation.
"""

    # Anomaly detection
    elif any(word in question for word in [
        "anomaly", "anomalies", "alert",
        "abnormal", "fault"
    ]):

        return f"""
### Anomaly Detection Report

- Total test readings: **{len(test)}**
- Detected anomalies: **{len(alerts)}**
- High severity: **{(alerts['severity'] == 'High').sum()}**
- Medium severity: **{(alerts['severity'] == 'Medium').sum()}**
- Low severity: **{(alerts['severity'] == 'Low').sum()}**
- Latest severity: **{row['severity']}**

Detection results are based on Isolation Forest.
"""

    # Satellite tracking
    elif any(word in question for word in [
        "tracking", "orbit", "location",
        "latitude", "longitude", "altitude",
        "starlink", "hubble", "iss"
    ]):

        return """
### Live Satellite Tracking

OrbitTrack uses:

- CelesTrak orbital data
- SGP4 orbital propagation
- Three.js 3D visualization
- Satellite.js

[Open 3D Satellite Tracker](http://127.0.0.1:8000/)

The tracker calculates satellite positions from
orbital elements. It does not receive direct
spacecraft sensor measurements.
"""

    # Recommendations
    elif any(word in question for word in [
        "recommend", "suggest", "action",
        "solution", "repair"
    ]):

        if row["severity"] == "High":

            return """
### Recommended Investigation

1. Verify the abnormal sensor reading.
2. Review recent telemetry trends.
3. Compare with mission operating limits.
4. Request engineering investigation.

Do not execute spacecraft commands based
solely on this experimental model.
"""

        elif row["severity"] == "Medium":

            return """
### Recommended Investigation

1. Increase monitoring frequency.
2. Review related sensor readings.
3. Investigate persistent deviations.
"""

        else:

            return """
### Recommended Investigation

Continue routine monitoring and review
telemetry trends against mission limits.
"""

    # Overall health
    elif any(word in question for word in [
        "health", "status", "condition", "summary"
    ]):

        return f"""
### Satellite Health Summary

- Health index: **{health:.2f}%**
- Detected anomalies: **{len(alerts)}**
- Temperature: **{row['temperature']:.2f} °C**
- Battery: **{row['battery']:.2f}%**
- Voltage: **{row['voltage']:.2f} V**
- Power: **{row['power']:.2f} W**
- Signal: **{row['signal']:.2f} dBm**
- Latest severity: **{row['severity']}**

The health index represents the proportion
of non-anomalous readings in the latest
100 test observations.
"""

    else:

        return """
I can answer questions about:

- Satellite health status
- Temperature and battery
- Voltage and power
- Communication signals
- Anomaly detection
- Failure prediction
- Root cause analysis
- Model accuracy
- Satellite tracking
- Investigation recommendations

Please ask a question related to these topics.
"""


def chatbot_panel(test, metrics, health, fm):

    st.title("🛰️ OrbitTrack AI Assistant")

    st.caption(
        "Intelligent Satellite Telemetry Assistant | "
        "Dataset-based responses"
    )

    if "satellite_messages" not in st.session_state:

        st.session_state.satellite_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am OrbitTrack AI Assistant. "
                    "Ask me about satellite health, anomalies, "
                    "failure predictions or model performance."
                )
            }
        ]

    cols = st.columns(3)

    questions = [
        "What is the satellite health status?",
        "What is the failure risk?",
        "Which model has the best accuracy?"
    ]

    selected_question = None

    for col, question in zip(cols, questions):

        if col.button(question, use_container_width=True):

            selected_question = question

    if st.button("Clear Chat"):

        st.session_state.satellite_messages = []

        st.rerun()

    for message in st.session_state.satellite_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    prompt = st.chat_input(
        "Ask OrbitTrack AI anything about telemetry..."
    )

    prompt = selected_question or prompt

    if prompt:

        st.session_state.satellite_messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Analysing telemetry results..."):

                response = get_response(
                    prompt,
                    test,
                    metrics,
                    health,
                    fm
                )

                st.markdown(response)

        st.session_state.satellite_messages.append({
            "role": "assistant",
            "content": response
        })