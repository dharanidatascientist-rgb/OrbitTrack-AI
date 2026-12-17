import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from generate import generate
from server import parse_tle, URL as TLE_URL
from chatbot import chatbot_panel

from self_healing import (
    self_healing_panel,
    recovery_simulation_panel,
    recovery_history_panel,
    self_learning_panel,
    load_history
)

st.set_page_config(
    page_title="OrbitTrack AI",
    page_icon="🛰️",
    layout="wide"
)

from pathlib import Path
import json
import requests
import streamlit as st
import streamlit.components.v1 as components

URL = TLE_URL.replace("FORMAT=tle", "FORMAT=TLE")
# Keep the full historical snapshot separate from the current feed.
@st.cache_data(show_spinner=False)
def backup_catalogue():
    return parse_tle(Path(__file__).with_name("active_satellites.txt").read_text(encoding="utf-8"))

@st.cache_data(ttl=7200, show_spinner="Loading CelesTrak orbits...")
def catalogue():
    response = requests.get(URL, timeout=(5, 18))
    response.raise_for_status()
    rows = parse_tle(response.text)
    if len(rows) <= 3:
        raise ValueError("Empty orbital catalogue")
    return rows


def tracking_panel(height=650):
    archived = False
    try:
        rows = catalogue()
        st.caption(f"{len(rows):,} CelesTrak records • SGP4 estimates updated every second. Reload after two hours for newer elements.")
    except (requests.RequestException, ValueError) as error:
        archived = True
        try:
            rows = backup_catalogue()
        except OSError:
            st.error("Upload active_satellites.txt beside app1.py in your GitHub repository.")
            return
        if not rows:
            st.error("No valid orbital records in active_satellites.txt.")
            return
        reason = type(error).__name__
        if getattr(error, "response", None) is not None:
            reason = f"HTTP {error.response.status_code}"
        st.warning(f"CelesTrak feed unavailable ({reason}). Showing {len(rows):,} archived records from December 2026. Positions are estimates and can be inaccurate.")
    html = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    payload = json.dumps(rows, separators=(",", ":")).replace("<", r"\u003c")
    # Adapt the repository's Flask page for an embedded Streamlit document.
    # The catalogue travels in the iframe so no browser request goes to localhost.
    start = html.find("const response = await fetch(")
    end = html.find("if (!Array.isArray(data))", start)
    if start < 0 or end < 0:
        st.error("Expected the original OrbitTrack index.html. Restore that file and retry.")
        return
    html = html[:start] + "const data = " + payload + ";\n" + html[end:]
    html = html.replace("http://localhost:8501", "https://orbittrack-ai-dzzblkpgkhpzrm33knfpwv.streamlit.app/")
    html = html.replace("setInterval(\n\n    loadSatellites,\n\n    3600000\n\n);", "")
    embedded = html.replace("</style>", """@media(max-width:940px){
 header strong, header button:last-child,#details {display:none}
 header{justify-content:center;padding:4px;gap:4px;height:46px}
 button,input{padding:7px 5px;font-size:12px}
 #scene{top:46px}
 #tools{top:99px;display:flex;white-space:nowrap;gap:4px;left:5px;transform:none;padding:3px}
 #searchbox{top:50px;left:5px;padding:4px;width:calc(100% - 10px);z-index:2}
 #options{top:144px;left:5px;right:auto;padding:4px;font-size:12px}
 #stats{bottom:40px;left:5px;font-size:12px;line-height:1.3;padding:6px;max-width:95%}
 footer{font-size:11px;text-align:center}
}
</style>""", 1)
    if archived:
        embedded = embedded.replace("<body>", '<body><div style="position:fixed;bottom:0;z-index:5;background:#562d10;color:white;padding:5px">Archived orbits • December 2026</div>')
    components.html(embedded, height=height, scrolling=False)
    st.download_button("Download full-screen tracker", embedded, "OrbitTrack.html", "text/html")


st.markdown("""
<style>

.stApp {
    background: #030b19;
    color: #dceafa;
}

[data-testid="stSidebar"] {
    background: #061426;
    border-right: 1px solid #16334e;
}

.block-container {
    padding: 1.5rem 1.6rem;
}

[data-testid="stMetric"] {
    background: #081a2e;
    border: 1px solid #16334e;
    border-radius: 8px;
    padding: 12px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #16334e !important;
}

h1, h2, h3 {
    color: #dceafa;
}

[data-testid="stSidebar"] label {
    color: #dceafa;
}

[data-testid="stMetricValue"] {
    color: #22d3ee;
}

[data-testid="stMetricLabel"] {
    color: #dceafa;
}

</style>
""", unsafe_allow_html=True)


F = [
    "temperature",
    "voltage",
    "battery",
    "power",
    "signal"
]

H = 10


st.sidebar.title("🛰️ OrbitTrack AI")

st.sidebar.caption(
    "Intelligent Satellite Mission Control"
)

page = st.sidebar.radio(
    "MISSION CONTROL",
    [
        "Overview",
        "Live Tracking",
        "Data Collection",
        "Preprocessing",
        "Anomaly Detection",
        "Failure Prediction",
        "Root Cause Analysis",
        "Smart Alerts",
        "Model Evaluation",
        "Autonomous Self-Healing",
        "Recovery Simulation",
        "Recovery History",
        "Self-Learning Intelligence",
        "AI Chatbot",
        "Reports"
    ]
)

st.sidebar.divider()

if page == "Live Tracking":

    st.title("🌍 Real-Time Satellite Tracking")

    st.caption(
        "Interactive 3D Earth | CelesTrak | SGP4"
    )

    tracking_panel(height=750)

    st.stop()

st.sidebar.subheader("Telemetry Dataset")

upload = st.sidebar.file_uploader(
    "Upload Telemetry CSV",
    type=["csv"]
)

seed = st.sidebar.number_input(
    "Simulation Seed",
    min_value=0,
    max_value=9999,
    value=42
)


@st.cache_data
def generate_dataset(seed):

    return generate(seed=seed)


try:

    if upload is not None:

        raw = pd.read_csv(upload)

        source = "Uploaded telemetry dataset"

    else:

        raw = generate_dataset(seed)

        source = "Synthetic telemetry demonstration"

except Exception as e:

    st.error(f"Dataset loading error: {e}")

    st.stop()


st.title("OrbitTrack | Mission Control")

st.caption("SAT-001 • " + source)

st.sidebar.caption(
    "Health telemetry is historical or synthetic. "
    "Orbital tracking is separate."
)

required_columns = F + ["timestamp"]

missing_columns = [
    c for c in required_columns
    if c not in raw.columns
]

if missing_columns:

    st.error(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )

    st.stop()


df = raw.copy()

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

for c in F:

    df[c] = pd.to_numeric(
        df[c],
        errors="coerce"
    )

for c in ["anomaly", "failure_event"]:

    if c in df.columns:

        df[c] = pd.to_numeric(
            df[c],
            errors="coerce"
        )

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=F + ["timestamp"]
)

df = df.drop_duplicates(
    subset=["timestamp"]
)

df = df.sort_values(
    "timestamp"
).reset_index(drop=True)

if len(df) < 100:

    st.error(
        "At least 100 valid telemetry records are required."
    )

    st.stop()


@st.cache_data
def analyse(df):

    # Chronological train-test split

    cut = int(len(df) * 0.7)

    train = df.iloc[:cut].copy()

    test = df.iloc[cut:].copy()

    # Select normal training observations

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
            "At least 25 normal training records required."
        )

    # Feature scaling

    scaler = StandardScaler()

    scaler.fit(normal[F])

    a = scaler.transform(normal[F])

    b = scaler.transform(test[F])
    models = {

        "Isolation Forest": IsolationForest(
            n_estimators=100,
            contamination=0.08,
            random_state=42
        ),

        "One-Class SVM": OneClassSVM(
            kernel="rbf",
            nu=0.08,
            gamma="scale"
        ),

        "LOF": LocalOutlierFactor(
            n_neighbors=20,
            novelty=True,
            contamination=0.08
        )
    }

    metrics = []

    matrices = {}

    # Train and evaluate models

    for name, model in models.items():

        model.fit(a)

        prediction = model.predict(b)

        prediction = (
            prediction == -1
        ).astype(int)

        test[name] = prediction

        if (
            "anomaly" in test.columns
            and test["anomaly"].isin([0, 1]).all()
        ):

            y_true = test["anomaly"]

            accuracy = accuracy_score(
                y_true, prediction
            )

            precision = precision_score(
                y_true,
                prediction,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                prediction,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                prediction,
                zero_division=0
            )

            metrics.append([
                name,
                accuracy,
                precision,
                recall,
                f1
            ])

            matrices[name] = confusion_matrix(
                y_true,
                prediction,
                labels=[0, 1]
            )

    z = np.abs(b)

    test["deviation"] = z.max(axis=1)

    test["contributor"] = np.array(F)[
        z.argmax(axis=1)
    ]

    test["severity"] = np.where(

        test["Isolation Forest"] == 0,

        "Normal",

        np.where(

            test["deviation"] >= 6,

            "High",

            np.where(

                test["deviation"] >= 3,

                "Medium",

                "Low"
            )
        )
    )

    test["risk"] = np.nan

    failure_metrics = None

    if (
        "failure_event" in df.columns
        and df["failure_event"].isin([0, 1]).all()
    ):

        y = pd.concat(

            [
                df["failure_event"].shift(-i)
                for i in range(1, H + 1)
            ],

            axis=1

        ).max(axis=1)

        # Feature extraction

        x = df[F].copy()

        for c in F:

            x[c + "_trend"] = (
                df[c] - df[c].shift(5)
            )

        # Prevent future-label leakage

        ix = np.arange(5, cut - H)

        tx = np.arange(cut, len(df))

        valid = tx[
            tx < len(df) - H
        ]

        if (
            len(ix) > 0
            and len(valid) > 0
            and y.iloc[ix].nunique() == 2
        ):

            rf = RandomForestClassifier(

                n_estimators=100,

                class_weight="balanced",

                random_state=42

            )

            rf.fit(
                x.iloc[ix],
                y.iloc[ix]
            )

            test["risk"] = rf.predict_proba(
                x.iloc[tx]
            )[:, 1]

            p = rf.predict(
                x.iloc[valid]
            )

            failure_metrics = {

                "Accuracy": accuracy_score(
                    y.iloc[valid], p
                ),

                "Precision": precision_score(
                    y.iloc[valid],
                    p,
                    zero_division=0
                ),

                "Recall": recall_score(
                    y.iloc[valid],
                    p,
                    zero_division=0
                ),

                "F1": f1_score(
                    y.iloc[valid],
                    p,
                    zero_division=0
                )
            }

    metrics_df = pd.DataFrame(

        metrics,

        columns=[
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1"
        ]
    )

    return (
        test,
        metrics_df,
        matrices,
        failure_metrics,
        z
    )

try:

    with st.spinner("Analysing satellite telemetry..."):

        test, metrics, matrices, fm, z = analyse(df)

except Exception as e:

    st.error(f"Machine learning error: {e}")

    st.stop()


row = test.iloc[-1]

alerts = test[
    test["Isolation Forest"] == 1
]

health = 100 * (
    1 - test["Isolation Forest"].tail(100).mean()
)

risk = row["risk"]

if page == "Overview":

    cols = st.columns(4)

    cols[0].metric(
        "Satellite Health Index",
        f"{health:.1f}%"
    )

    cols[1].metric(
        "Detected Anomalies",
        len(alerts)
    )

    cols[2].metric(
        "Failure Model Score",
        "N/A" if pd.isna(risk) else f"{risk:.1%}"
    )

    cols[3].metric(
        "Battery Level",
        f"{row['battery']:.1f}%"
    )

    left, right = st.columns([1.65, 1])

    with left:

        with st.container(border=True):

            st.subheader("🌍 Live Orbital Tracking")

            tracking_panel(height=550)

    with right:

        with st.container(border=True):

            st.subheader("📡 Satellite Telemetry")

            sensors = [

                ("Temperature", "temperature", "°C"),

                ("Bus Voltage", "voltage", "V"),

                ("Battery Level", "battery", "%"),

                ("Power Consumption", "power", "W"),

                ("Signal Strength", "signal", "dBm")
            ]

            for label, c, unit in sensors:

                st.write(
                    f"{label} — **{row[c]:.2f} {unit}**"
                )

            st.caption(
                "Latest historical or simulated reading"
            )

        with st.container(border=True):

            st.subheader("Mission Health")

            gauge = go.Figure(

                go.Indicator(

                    mode="gauge+number",

                    value=health,

                    number={"suffix": "%"},

                    title={"text": "Health Index"},

                    gauge={

                        "axis": {"range": [0, 100]},

                        "bar": {"color": "#22d3ee"},

                        "steps": [

                            {
                                "range": [0, 40],
                                "color": "#492536"
                            },

                            {
                                "range": [40, 70],
                                "color": "#59462a"
                            },

                            {
                                "range": [70, 100],
                                "color": "#123d49"
                            }
                        ]
                    }
                )
            )

            gauge.update_layout(
                height=230,
                template="plotly_dark",
                paper_bgcolor="#081a2e",
                margin=dict(l=20, r=20, t=40, b=10)
            )

            st.plotly_chart(
                gauge,
                use_container_width=True
            )

            st.write(
                "Latest Severity:",
                row["severity"]
            )

            st.write(
                "Largest Sensor Deviation:",
                row["contributor"]
            )

    a, b, c = st.columns([1, 1.3, 1])

    with a:

        with st.container(border=True):

            st.subheader("Recent Events")

            st.dataframe(

                alerts[
                    [
                        "timestamp",
                        "severity",
                        "contributor"
                    ]
                ].tail(6),

                hide_index=True,

                use_container_width=True
            )

    with b:

        with st.container(border=True):

            st.subheader("Telemetry Trends")

            sensor = st.selectbox(
                "Select Sensor",
                F
            )

            chart = px.line(

                test.tail(200),

                x="timestamp",

                y=sensor,

                color_discrete_sequence=["#22d3ee"],

                template="plotly_dark"
            )

            chart.update_layout(

                height=280,

                margin=dict(l=5, r=5, t=5, b=5)
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

    with c:

        with st.container(border=True):

            st.subheader("Subsystem Deviations")

            chart = px.bar(

                x=z[-1],

                y=F,

                orientation="h",

                labels={
                    "x": "Standardized Deviation",
                    "y": "Subsystem"
                },

                color_discrete_sequence=["#22d3ee"],

                template="plotly_dark"
            )

            chart.update_layout(

                height=280,

                margin=dict(l=5, r=5, t=5, b=5)
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )
elif page == "Data Collection":

    st.header("📂 Telemetry Data Collection")

    a, b, c = st.columns(3)

    a.metric("Total Records", len(raw))

    b.metric("Total Attributes", len(raw.columns))

    c.metric(
        "Missing Values",
        int(raw.isnull().sum().sum())
    )

    st.write("Dataset Source:", source)

    st.subheader("Dataset Preview")

    st.dataframe(
        raw,
        use_container_width=True
    )

    st.subheader("Dataset Description")

    st.dataframe(
        raw.describe(include="all"),
        use_container_width=True
    )

    st.download_button(

        "Download Source Dataset",

        raw.to_csv(index=False),

        "telemetry.csv",

        mime="text/csv"
    )

elif page == "Preprocessing":

    st.header("⚙️ Data Preprocessing")

    a, b, c = st.columns(3)

    a.metric("Original Records", len(raw))

    b.metric("Cleaned Records", len(df))

    c.metric(
        "Removed Records",
        len(raw) - len(df)
    )

    st.subheader("Preprocessing Techniques")

    techniques = pd.DataFrame({

        "Technique": [

            "Missing Value Removal",

            "Duplicate Removal",

            "Timestamp Conversion",

            "Numeric Conversion",

            "Standardization",

            "Chronological Train-Test Split"
        ],

        "Description": [

            "Remove invalid required values",

            "Remove duplicate timestamps",

            "Convert timestamps to datetime",

            "Convert sensor values to numeric",

            "Apply StandardScaler to model features",

            "70% Training and 30% Testing"
        ]
    })

    st.dataframe(
        techniques,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Cleaned Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.caption(
        "StandardScaler is fitted using the training "
        "baseline only, not the test dataset."
    )

    st.download_button(

        "Download Preprocessed Dataset",

        df.to_csv(index=False),

        "cleaned_telemetry.csv",

        mime="text/csv"
    )

elif page == "Anomaly Detection":

    st.header("🔍 ML-Based Anomaly Detection")

    model = st.selectbox(

        "Select Machine Learning Model",

        [
            "Isolation Forest",
            "One-Class SVM",
            "LOF"
        ]
    )

    sensor = st.selectbox(
        "Select Telemetry Parameter",
        F
    )

    normal_count = int(
        (test[model] == 0).sum()
    )

    anomaly_count = int(
        (test[model] == 1).sum()
    )

    a, b, c = st.columns(3)

    a.metric("Test Records", len(test))

    b.metric("Normal Records", normal_count)

    c.metric("Anomalies", anomaly_count)

    display = test.copy()

    display["Status"] = display[model].map({

        0: "Normal",

        1: "Anomaly"
    })

    fig = px.scatter(

        display,

        x="timestamp",

        y=sensor,

        color="Status",

        color_discrete_map={

            "Normal": "#22d3ee",

            "Anomaly": "#f97316"
        },

        template="plotly_dark",

        title=f"{model} - Anomaly Detection"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    pie = px.pie(

        names=["Normal", "Anomaly"],

        values=[normal_count, anomaly_count],

        hole=0.5,

        template="plotly_dark"
    )

    st.plotly_chart(
        pie,
        use_container_width=True
    )

    st.dataframe(

        display[
            [
                "timestamp",
                sensor,
                "Status"
            ]
        ],

        use_container_width=True
    )


elif page == "Failure Prediction":

    st.header("📈 Predictive Failure Analysis")

    st.caption(
        "Random Forest predicts a labelled failure "
        "event within the next 10 telemetry readings."
    )

    if pd.isna(risk):

        st.info(
            "Failure prediction requires binary "
            "failure_event labels with both classes "
            "available in training."
        )

    else:

        if risk >= 0.7:

            level = "High"

        elif risk >= 0.3:

            level = "Medium"

        else:

            level = "Low"

        a, b, c = st.columns(3)

        a.metric(
            "Failure Model Score",
            f"{risk:.2%}"
        )

        b.metric("Risk Category", level)

        c.metric("Prediction Horizon", "10 readings")

        fig = px.line(

            test,

            x="timestamp",

            y="risk",

            title="Predicted Failure Risk",

            template="plotly_dark",

            color_discrete_sequence=["#f97316"]
        )

        fig.update_yaxes(
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if fm is not None:

            st.subheader("Failure Model Performance")

            result = pd.DataFrame({

                "Metric": list(fm.keys()),

                "Score (%)": [
                    value * 100
                    for value in fm.values()
                ]
            })

            st.dataframe(
                result,
                hide_index=True,
                use_container_width=True
            )

            st.plotly_chart(

                px.bar(

                    result,

                    x="Metric",

                    y="Score (%)",

                    template="plotly_dark",

                    color="Metric"
                ),

                use_container_width=True
            )

        st.warning(
            "These scores are experimental and "
            "uncalibrated. They are not verified "
            "spacecraft failure probabilities."
        )

elif page == "Root Cause Analysis":

    st.header("🧠 AI-Based Root Cause Analysis")

    i = st.slider(

        "Select Test Reading",

        min_value=0,

        max_value=len(test) - 1,

        value=len(test) - 1
    )

    selected_row = test.iloc[i]

    a, b, c = st.columns(3)

    a.metric(
        "Largest Deviation",
        selected_row["contributor"]
    )

    b.metric(
        "Severity",
        selected_row["severity"]
    )

    c.metric(
        "Deviation Score",
        f"{selected_row['deviation']:.2f}"
    )

    fig = px.bar(

        x=F,

        y=z[i],

        labels={

            "x": "Telemetry Parameter",

            "y": "Absolute Standardized Deviation"
        },

        title="Subsystem Contribution Analysis",

        template="plotly_dark",

        color=z[i],

        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Diagnostic Explanation")

    st.write(

        f"The parameter **{selected_row['contributor']}** "
        "has the largest deviation from the "
        "training baseline."
    )

    recommendations = {

        "temperature":
            "Review thermal readings and operating limits.",

        "voltage":
            "Investigate electrical bus voltage trends.",

        "battery":
            "Review charging and discharge behaviour.",

        "power":
            "Investigate unexpected subsystem power loads.",

        "signal":
            "Review communication and ground station conditions."
    }

    st.info(

        recommendations.get(

            selected_row["contributor"],

            "Review the telemetry history."
        )
    )

    st.caption(
        "Statistical deviation analysis does not "
        "establish a confirmed physical root cause."
    )

elif page == "Smart Alerts":

    st.header("🔔 Smart Alert and Notification System")

    high = int(
        (alerts["severity"] == "High").sum()
    )

    medium = int(
        (alerts["severity"] == "Medium").sum()
    )

    low = int(
        (alerts["severity"] == "Low").sum()
    )

    a, b, c, d = st.columns(4)

    a.metric("Total Alerts", len(alerts))

    b.metric("High Severity", high)

    c.metric("Medium Severity", medium)

    d.metric("Low Severity", low)

    severity = st.selectbox(

        "Filter Alert Severity",

        ["All", "High", "Medium", "Low"]
    )

    filtered = alerts.copy()

    if severity != "All":

        filtered = filtered[
            filtered["severity"] == severity
        ]

    if not alerts.empty:

        fig = px.pie(

            alerts,

            names="severity",

            title="Alert Severity Distribution",

            hole=0.45,

            template="plotly_dark",

            color="severity",

            color_discrete_map={

                "High": "#ef4444",

                "Medium": "#f59e0b",

                "Low": "#22d3ee"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("No anomalies detected.")

    st.subheader("Alert History")

    st.dataframe(

        filtered[
            [
                "timestamp",
                "severity",
                "contributor",
                "deviation"
            ]
        ].sort_values(
            "timestamp",
            ascending=False
        ),

        use_container_width=True
    )

    st.download_button(

        "Download Alert History",

        filtered.to_csv(index=False),

        "satellite_alerts.csv",

        mime="text/csv"
    )

elif page == "Model Evaluation":

    st.header("📊 Machine Learning Model Evaluation")

    if metrics.empty:

        st.info(
            "Binary anomaly labels are required "
            "to calculate evaluation metrics."
        )

    else:

        result = metrics.copy()

        metric_columns = [

            "Accuracy",

            "Precision",

            "Recall",

            "F1"
        ]

        result[metric_columns] = (

            result[metric_columns] * 100

        ).round(2)

        best = result.sort_values(

            "F1",

            ascending=False

        ).iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "Best Model by F1",
            best["Model"]
        )

        b.metric(
            "Accuracy",
            f"{best['Accuracy']:.2f}%"
        )

        c.metric(
            "Precision",
            f"{best['Precision']:.2f}%"
        )

        d.metric(
            "F1 Score",
            f"{best['F1']:.2f}%"
        )

        st.subheader("Overall Model Performance")

        st.dataframe(

            result,

            hide_index=True,

            use_container_width=True
        )

        fig = px.bar(

            result,

            x="Model",

            y=metric_columns,

            barmode="group",

            title="Machine Learning Model Comparison",

            template="plotly_dark"
        )

        fig.update_yaxes(

            range=[0, 100],

            title="Performance (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Confusion Matrix")

        selected_model = st.selectbox(

            "Select Model",

            list(matrices.keys())
        )

        fig = px.imshow(

            matrices[selected_model],

            text_auto=True,

            x=["Normal", "Anomaly"],

            y=["Normal", "Anomaly"],

            labels={

                "x": "Predicted",

                "y": "Actual",

                "color": "Count"
            },

            color_continuous_scale="Blues",

            title=selected_model + " Confusion Matrix"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.success(
            f"Best evaluated model by F1 score: "
            f"{best['Model']}"
        )

elif page == "Autonomous Self-Healing":
    self_healing_panel(df, test)

elif page == "Recovery Simulation":
    recovery_simulation_panel(df)

elif page == "Recovery History":
    recovery_history_panel()

elif page == "Self-Learning Intelligence":
    self_learning_panel()

elif page == "AI Chatbot":

    chatbot_panel(

        test,

        metrics,

        health,

        fm
    )

elif page == "Reports":

    st.header("📑 Satellite Intelligence Reports")

    summary = pd.DataFrame({

        "Parameter": [

            "Dataset Source",

            "Total Records",

            "Cleaned Records",

            "Test Records",

            "Detected Anomalies",

            "Health Index",

            "Failure Model Score",

            "Temperature",

            "Battery",

            "Voltage",

            "Power",

            "Signal",

            "Latest Severity"
        ],

        "Value": [

            source,

            len(raw),

            len(df),

            len(test),

            len(alerts),

            f"{health:.2f}%",

            "N/A" if pd.isna(risk) else f"{risk:.2%}",

            f"{row['temperature']:.2f} °C",

            f"{row['battery']:.2f}%",

            f"{row['voltage']:.2f} V",

            f"{row['power']:.2f} W",

            f"{row['signal']:.2f} dBm",

            row["severity"]
        ]
    })

    st.subheader("Mission Summary Report")

    st.dataframe(

        summary,

        hide_index=True,

        use_container_width=True
    )

    st.download_button(

        "Download Mission Summary",

        summary.to_csv(index=False),

        "mission_summary.csv",

        mime="text/csv"
    )

    st.download_button(

        "Download Analysed Telemetry",

        test.to_csv(index=False),

        "analysis.csv",

        mime="text/csv"
    )

    st.download_button(

        "Download Model Evaluation",

        metrics.to_csv(index=False),

        "model_metrics.csv",

        mime="text/csv"
    )

    st.download_button(

        "Download Anomaly Report",

        alerts.to_csv(index=False),

        "anomaly_report.csv",

        mime="text/csv"
    )

    st.download_button(

        "Download Cleaned Dataset",

        df.to_csv(index=False),

        "cleaned_telemetry.csv",

        mime="text/csv"
    )

    st.subheader("Autonomous Recovery Report")
    history = load_history()
    if history.empty:
        st.info("No recovery history available.")
    else:
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.download_button("Download Self-Healing Report", history.to_csv(index=False), "self_healing_report.csv", mime="text/csv")

st.divider()

st.caption(
    "OrbitTrack AI | Intelligent Satellite Telemetry |"
    "Anomaly Detection| Predictive Failure Analysis | Simulated Self-Healing | "
    
)