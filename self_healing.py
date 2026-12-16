import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


# ==========================================
# 1. CONFIGURATION
# ==========================================

FEATURES = [
    "temperature",
    "voltage",
    "battery",
    "power",
    "signal"
]

DB_PATH = Path(__file__).resolve().parent / "recovery.db"


# ==========================================
# 2. RECOVERY STRATEGIES
# ==========================================

STRATEGIES = {

    "temperature": [
        "Thermal control adjustment",
        "Reduce simulated thermal load",
        "Activate backup thermal control"
    ],

    "voltage": [
        "Voltage stabilization",
        "Simulate power bus regulation",
        "Activate backup voltage regulator"
    ],

    "battery": [
        "Battery charge management",
        "Reduce simulated battery load",
        "Activate backup power source"
    ],

    "power": [
        "Optimize power consumption",
        "Reduce non-essential subsystem load",
        "Redistribute simulated power"
    ],

    "signal": [
        "Communication optimization",
        "Simulate antenna adjustment",
        "Activate backup communication channel"
    ]
}

# Assumed recovery effectiveness in simulation

EFFECTIVENESS = [0.35, 0.60, 0.85]


# ==========================================
# 3. DATABASE INITIALIZATION
# ==========================================

def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS recovery (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                subsystem TEXT,
                action TEXT,
                before_score REAL,
                after_score REAL,
                reward REAL,
                status TEXT
            )
        """)

        conn.commit()


# ==========================================
# 4. SAVE RECOVERY HISTORY
# ==========================================

def save_recovery(result):

    initialize_database()

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO recovery (
                timestamp,
                subsystem,
                action,
                before_score,
                after_score,
                reward,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (

            datetime.now(timezone.utc).isoformat(),

            result["subsystem"],

            result["action"],

            result["before_score"],

            result["after_score"],

            result["reward"],

            result["status"]

        ))

        conn.commit()


# ==========================================
# 5. LOAD RECOVERY HISTORY
# ==========================================

def load_history():

    initialize_database()

    with sqlite3.connect(DB_PATH) as conn:

        return pd.read_sql_query(
            "SELECT * FROM recovery ORDER BY id DESC",
            conn
        )


# ==========================================
# 6. LEARNING FROM PREVIOUS RECOVERY
# ==========================================

def select_action(subsystem, exploration=0.15):

    history = load_history()

    actions = STRATEGIES[subsystem]

    previous = history[
        history["subsystem"] == subsystem
    ]

    rng = np.random.default_rng()

    # Explore different recovery actions

    if rng.random() < exploration:

        return str(rng.choice(actions))

    # Try strategies without previous experience

    untested = [
        action for action in actions
        if action not in previous["action"].values
    ]

    if untested:

        return untested[0]

    # Select the strategy with the best mean reward

    rewards = previous.groupby(
        "action"
    )["reward"].mean()

    return rewards.idxmax()


# ==========================================
# 7. TRAIN NORMAL BASELINE MODEL
# ==========================================

@st.cache_resource
def train_recovery_model(df):

    cut = int(len(df) * 0.7)

    train = df.iloc[:cut].copy()

    if (
        "anomaly" in train.columns
        and train["anomaly"].isin([0, 1]).all()
    ):

        normal = train[
            train["anomaly"] == 0
        ]

    else:

        normal = train

    if len(normal) < 25:

        raise ValueError(
            "At least 25 baseline readings are required."
        )

    scaler = StandardScaler()

    scaled = scaler.fit_transform(
        normal[FEATURES]
    )

    model = IsolationForest(
        n_estimators=100,
        contamination=0.08,
        random_state=42
    )

    model.fit(scaled)

    return scaler, model


# ==========================================
# 8. CALCULATE SENSOR HEALTH
# ==========================================

def calculate_health(values, scaler):

    values_df = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    scaled = scaler.transform(values_df)[0]

    deviation = np.mean(np.abs(scaled))

    # Experimental health score

    health = 100 * np.exp(-deviation / 4)

    return float(np.clip(health, 0, 100))


# ==========================================
# 9. SIMULATED CORRECTIVE ACTION
# ==========================================

def simulate_action(values, subsystem, action, scaler):

    recovered = np.array(
        values,
        dtype=float
    ).copy()

    index = FEATURES.index(subsystem)

    action_index = STRATEGIES[subsystem].index(
        action
    )

    effectiveness = EFFECTIVENESS[action_index]

    normal_target = scaler.mean_[index]

    current_value = recovered[index]

    # Move the affected simulated sensor
    # towards its learned normal baseline

    recovered[index] = (

        current_value
        + effectiveness * (
            normal_target - current_value
        )

    )

    return recovered


# ==========================================
# 10. AUTONOMOUS RECOVERY ENGINE
# ==========================================

def autonomous_recovery(
    values,
    scaler,
    model,
    max_attempts=5
):

    original = np.array(
        values,
        dtype=float
    )

    current = original.copy()

    initial_health = calculate_health(
        original,
        scaler
    )

    recovery_steps = []

    for attempt in range(max_attempts):

        current_df = pd.DataFrame(
            [current],
            columns=FEATURES
        )

        scaled = scaler.transform(current_df)

        prediction = model.predict(scaled)[0]

        deviations = np.abs(scaled[0])

        # Stop if the model considers the reading normal

        if prediction == 1:

            break

        # Identify the largest sensor deviation

        subsystem = FEATURES[
            np.argmax(deviations)
        ]

        # Select recovery strategy

        action = select_action(subsystem)

        before_score = calculate_health(
            current,
            scaler
        )

        # Simulate recovery

        candidate = simulate_action(
            current,
            subsystem,
            action,
            scaler
        )

        after_score = calculate_health(
            candidate,
            scaler
        )

        candidate_df = pd.DataFrame(
            [candidate],
            columns=FEATURES
        )

        new_prediction = model.predict(
            scaler.transform(candidate_df)
        )[0]

        # Reward based on health improvement

        reward = after_score - before_score

        if new_prediction == 1:

            reward += 10

        # Verify the recovery

        if new_prediction == 1:

            status = "Recovered"

        elif after_score > before_score:

            status = "Partially Recovered"

        else:

            status = "Recovery Failed"

        result = {

            "attempt": attempt + 1,

            "subsystem": subsystem,

            "action": action,

            "before_score": before_score,

            "after_score": after_score,

            "reward": reward,

            "status": status

        }

        save_recovery(result)

        recovery_steps.append(result)

        # Accept only improvements

        if after_score > before_score:

            current = candidate

        if new_prediction == 1 and after_score > before_score:

            break

    final_health = calculate_health(
        current,
        scaler
    )

    final_df = pd.DataFrame(
        [current],
        columns=FEATURES
    )

    final_prediction = model.predict(
        scaler.transform(final_df)
    )[0]

    return {

        "original": original,

        "recovered": current,

        "before_health": initial_health,

        "after_health": final_health,

        "steps": recovery_steps,

        "status": (
            "Normal after simulation"
            if final_prediction == 1
            else "Further investigation required"
        )

    }


# ==========================================
# 11. DISPLAY RECOVERY RESULTS
# ==========================================

def display_results(result):

    before = result["before_health"]

    after = result["after_health"]

    improvement = after - before

    a, b, c = st.columns(3)

    a.metric(
        "Health Before Recovery",
        f"{before:.2f}%"
    )

    b.metric(
        "Health After Recovery",
        f"{after:.2f}%"
    )

    c.metric(
        "Health Improvement",
        f"{improvement:.2f} points"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Before Recovery",
            x=["Simulated Health"],
            y=[before],
            marker_color="#f97316"
        )
    )

    fig.add_trace(
        go.Bar(
            name="After Recovery",
            x=["Simulated Health"],
            y=[after],
            marker_color="#22d3ee"
        )
    )

    fig.update_layout(
        title="Before vs After Recovery",
        barmode="group",
        template="plotly_dark",
        yaxis=dict(range=[0, 100])
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    comparison = pd.DataFrame({

        "Sensor": FEATURES,

        "Before Recovery": result["original"],

        "After Recovery": result["recovered"]

    })

    comparison["Change"] = (

        comparison["After Recovery"]
        - comparison["Before Recovery"]

    )

    st.subheader("Telemetry Comparison")

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Autonomous Recovery Decisions")

    if result["steps"]:

        steps = pd.DataFrame(result["steps"])

        st.dataframe(
            steps,
            hide_index=True,
            use_container_width=True
        )

    else:

        st.info(
            "The baseline model considers this reading normal."
        )

    if result["status"] == "Normal after simulation":

        st.success(result["status"])

    else:

        st.warning(result["status"])

    st.caption(
        "Recovery results are simulated and do not "
        "represent actual spacecraft repair."
    )


# ==========================================
# 12. AUTONOMOUS SELF-HEALING PAGE
# ==========================================

def self_healing_panel(df, test):

    st.header("Autonomous Self-Healing AI")

    st.caption(
        "Detect → Diagnose → Decide → Recover → Verify → Learn"
    )

    st.info(
        "All recovery actions are performed on virtual "
        "telemetry. No real satellite commands are sent."
    )

    scaler, model = train_recovery_model(df)

    anomalies = test[
        test["Isolation Forest"] == 1
    ]

    a, b = st.columns(2)

    a.metric(
        "Detected Anomalies",
        len(anomalies)
    )

    b.metric(
        "Available Recovery Strategies",
        sum(len(v) for v in STRATEGIES.values())
    )

    if anomalies.empty:

        st.info("No anomalies available for recovery.")

        return

    selected = st.selectbox(

        "Select Abnormal Telemetry Reading",

        anomalies.index.tolist(),

        format_func=lambda i: (
            str(anomalies.loc[i, "timestamp"])
            + " | "
            + str(anomalies.loc[i, "severity"])
        )
    )

    reading = anomalies.loc[selected]

    st.subheader("Detected Fault")

    st.write(
        "Affected sensor:",
        reading["contributor"]
    )

    st.write(
        "Severity:",
        reading["severity"]
    )

    attempts = st.slider(
        "Maximum Recovery Attempts",
        1,
        10,
        5
    )

    if st.button(
        "Start Autonomous Self-Healing",
        type="primary"
    ):

        with st.spinner(
            "Selecting and verifying recovery strategies..."
        ):

            result = autonomous_recovery(

                reading[FEATURES].to_numpy(dtype=float),

                scaler,

                model,

                max_attempts=attempts

            )

            st.session_state["healing_result"] = result

            st.session_state["healing_reading"] = str(
                reading["timestamp"]
            )

    if (
        "healing_result" in st.session_state
        and st.session_state.get("healing_reading")
        == str(reading["timestamp"])
    ):

        display_results(
            st.session_state["healing_result"]
        )


# ==========================================
# 13. RECOVERY SIMULATION PAGE
# ==========================================

def recovery_simulation_panel(df):

    st.header("Satellite Recovery Simulation")

    st.caption(
        "Inject an artificial sensor fault and test recovery."
    )

    scaler, model = train_recovery_model(df)

    subsystem = st.selectbox(
        "Select Satellite Subsystem",
        FEATURES
    )

    direction = st.radio(
        "Fault Direction",
        ["Increase", "Decrease"]
    )

    magnitude = st.slider(
        "Fault Magnitude (Standard Deviations)",
        1.0,
        12.0,
        6.0
    )

    attempts = st.slider(
        "Maximum Recovery Attempts",
        1,
        10,
        5,
        key="simulation_attempts"
    )

    values = scaler.mean_.copy()

    index = FEATURES.index(subsystem)

    sign = 1 if direction == "Increase" else -1

    scale = scaler.scale_[index]

    values[index] += sign * magnitude * scale

    st.subheader("Artificial Fault Injection")

    injected = pd.DataFrame({

        "Sensor": FEATURES,

        "Normal Baseline": scaler.mean_,

        "Fault Injected": values

    })

    st.dataframe(
        injected,
        hide_index=True,
        use_container_width=True
    )

    if st.button(
        "Run Recovery Simulation",
        type="primary"
    ):

        result = autonomous_recovery(

            values,

            scaler,

            model,

            max_attempts=attempts

        )

        st.session_state["simulation_result"] = result

    if "simulation_result" in st.session_state:

        st.caption("Most recently executed simulation")

        display_results(
            st.session_state["simulation_result"]
        )


# ==========================================
# 14. RECOVERY HISTORY PAGE
# ==========================================

def recovery_history_panel():

    st.header("Satellite Recovery History")

    history = load_history()

    if history.empty:

        st.info(
            "Run a recovery simulation to generate history."
        )

        return

    total = len(history)

    successful = int(
        (history["status"] == "Recovered").sum()
    )

    partial = int(
        (
            history["status"] == "Partially Recovered"
        ).sum()
    )

    a, b, c = st.columns(3)

    a.metric(
        "Total Recovery Actions",
        total
    )

    b.metric(
        "Successful Actions",
        successful
    )

    c.metric(
        "Partial Recoveries",
        partial
    )

    fig = px.pie(

        history,

        names="status",

        title="Recovery Outcome Distribution",

        hole=0.45,

        template="plotly_dark"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        history,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(

        "Download Recovery History",

        history.to_csv(index=False),

        "recovery_history.csv",

        mime="text/csv"

    )


# ==========================================
# 15. SELF-LEARNING INTELLIGENCE PAGE
# ==========================================

def self_learning_panel():

    st.header("Self-Learning Satellite Intelligence")

    st.caption(
        "Reward-based adaptive recovery strategy selection"
    )

    history = load_history()

    if history.empty:

        st.info(
            "Execute recovery simulations to collect "
            "learning experience."
        )

        return

    learning = history.groupby(

        ["subsystem", "action"]

    ).agg(

        Attempts=("reward", "count"),

        Average_Reward=("reward", "mean"),

        Total_Reward=("reward", "sum")

    ).reset_index()

    learning = learning.sort_values(
        "Average_Reward",
        ascending=False
    )

    a, b, c = st.columns(3)

    a.metric(
        "Learning Experiences",
        len(history)
    )

    b.metric(
        "Strategies Explored",
        len(learning)
    )

    c.metric(
        "Average Reward",
        f"{history['reward'].mean():.2f}"
    )

    st.subheader("Learned Recovery Strategies")

    st.dataframe(
        learning,
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(

        learning,

        x="action",

        y="Average_Reward",

        color="subsystem",

        title="Recovery Strategy Performance",

        template="plotly_dark"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    ordered = history.sort_values("id").copy()

    ordered["Cumulative Reward"] = (
        ordered["reward"].cumsum()
    )

    fig = px.line(

        ordered,

        x="id",

        y="Cumulative Reward",

        markers=True,

        title="Accumulated Recovery Rewards",

        template="plotly_dark"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Preferred Recovery Strategy")

    best = learning.loc[
        learning.groupby(
            "subsystem"
        )["Average_Reward"].idxmax()
    ]

    st.dataframe(
        best,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The agent uses epsilon-greedy reward-based "
        "action selection. This is a simplified "
        "multi-armed bandit learning approach."
    )