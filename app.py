import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import altair as alt
from sklearn.ensemble import IsolationForest
from datetime import datetime

st.set_page_config(layout="wide", page_title="AI-IDS Upgraded Demo")

# -----------------------------
# Initialize session state
# -----------------------------
def init_state():
    if "df" not in st.session_state:
        st.session_state.df = pd.DataFrame(
            columns=["timestamp","src_ip","dst_ip","port","packet_size","label"]
        )
    if "blacklist" not in st.session_state:
        st.session_state.blacklist = {"192.168.1.50","172.16.0.5","10.10.1.2"}
    if "geo_map" not in st.session_state:
        st.session_state.geo_map = {
            "192.168.1": (28.6139, 77.2090),  # Delhi
            "192.168.10": (19.0760, 72.8777), # Mumbai
            "10.0.0": (37.7749, -122.4194),   # San Francisco
            "172.16.0": (51.5074, -0.1278),   # London
            "10.10.1": (40.7128, -74.0060)    # New York
        }

init_state()

# --------------------------------------
# Background CSS
# --------------------------------------
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://i.ibb.co/F0D8y4H/cyber-bg.jpg");
    background-size: cover;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# --------------------------------------
# Helper functions
# --------------------------------------
def random_ip(prefixes=None):
    if prefixes is None:
        prefixes = ["192.168.1","192.168.10","10.0.0","172.16.0","10.10.1"]
    prefix = np.random.choice(prefixes)
    return f"{prefix}.{np.random.randint(2,255)}"

def generate_packet(attack=False):
    src = random_ip()
    dst = random_ip(["10.0.0","10.0.0","10.0.0"])
    ports = [80,443,22,21,23,53,445,3389,8080,3306]
    weights = [0.25,0.2,0.15,0.05,0.03,0.05,0.03,0.02,0.1,0.02]
    port = int(np.random.choice(ports, p=np.array(weights)/sum(weights)))

    if attack:
        choice = np.random.choice(["big_packet","telnet","ssh","scan"])
        if choice == "big_packet":
            packet_size = np.random.randint(1000,1800)
        elif choice == "telnet":
            port = np.random.choice([21,23,445])
            packet_size = np.random.randint(800,1000)
        elif choice == "ssh":
            port = 22
            packet_size = np.random.randint(100,200)
        else:
            port = np.random.choice(ports)
            packet_size = np.random.randint(60,120)
    else:
        packet_size = np.random.randint(50,500)

    return {
        "timestamp": datetime.now(),
        "src_ip": src,
        "dst_ip": dst,
        "port": int(port),
        "packet_size": int(packet_size),
        "label": "attack" if attack else "normal"
    }

def port_risk(port):
    high = {21,23,445,3389,3306}
    medium = {8080,22}
    if port in high:
        return 1.0
    if port in medium:
        return 0.5
    return 0.1

def explain(row, anomaly_score):
    psize_score = min(row["packet_size"]/1500,1)
    pr = port_risk(row["port"])
    total = anomaly_score + psize_score + pr
    if total == 0:
        return "Anomaly:33%, Packet:33%, Port:34%"
    return (
        f"Anomaly:{int(100*anomaly_score/total)}%, "
        f"Packet:{int(100*psize_score/total)}%, "
        f"Port:{int(100*pr/total)}%"
    )

def classify_category(row, recent_df):
    if row["src_ip"] in st.session_state.blacklist:
        return "Known Bad IP"
    if row["packet_size"] > 1000:
        return "DDoS"
    if row["port"] in [21,23,445] and row["packet_size"] > 700:
        return "FTP/Telnet Exploit"
    same_traffic = recent_df[
        (recent_df["src_ip"]==row["src_ip"]) &
        (recent_df["port"]==row["port"])
    ]
    if len(same_traffic) >= 3:
        return "Brute Force"
    if recent_df[recent_df["src_ip"]==row["src_ip"]]["port"].nunique() >= 5:
        return "Port Scan"
    return "Unknown"

def infer(df, contamination):
    if len(df) < 5:
        return np.ones(len(df)), np.zeros(len(df))
    X = df[["port","packet_size"]].values
    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(X)
    scores = -model.decision_function(X)
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    return preds, scores

# --------------------------------------
# Sidebar
# --------------------------------------
st.sidebar.header("Controls")
contamination = st.sidebar.slider("Anomaly sensitivity", 0.01, 0.5, 0.3)
gen_type = st.sidebar.selectbox("Generate Traffic", ["Mixed","Normal only","Attack only"])
num_generate = st.sidebar.slider("Number of packets", 1, 50, 5)
show_map = st.sidebar.checkbox("Show Map", True)

# --------------------------------------
# UI top buttons
# --------------------------------------
st.title("🔐 AI-Integrated Intrusion Detection System — Upgraded Demo")

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("Generate Packets"):
        for _ in range(num_generate):
            attack_flag = (
                True if gen_type=="Attack only" else
                False if gen_type=="Normal only" else
                (np.random.rand() < 0.35)
            )
            pkt = generate_packet(attack_flag)
            st.session_state.df = pd.concat(
                [st.session_state.df, pd.DataFrame([pkt])],
                ignore_index=True
            )

with col2:
    if st.button("Clear All Data"):
        st.session_state.df = st.session_state.df.iloc[0:0]

with col3:
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        u = pd.read_csv(uploaded)
        if "timestamp" not in u.columns:
            u["timestamp"] = datetime.now()
        st.session_state.df = pd.concat(
            [st.session_state.df, u[st.session_state.df.columns]],
            ignore_index=True
        )
        st.success("CSV loaded.")

df = st.session_state.df.copy()

# --------------------------------------
# Inference
# --------------------------------------
if not df.empty:
    preds, scores = infer(df, contamination)
    df["model_pred"] = preds
    df["anomaly_score"] = scores
    df["Prediction"] = df["model_pred"].apply(lambda x: "Normal" if x==1 else "Attack")
    df["port_risk"] = df["port"].apply(port_risk)
    df["ps_norm"] = df["packet_size"].apply(lambda x: min(x/1500,1))
    df["risk_score"] = ((0.5*df["anomaly_score"] + 0.3*df["ps_norm"] + 0.2*df["port_risk"]) * 100).astype(int)
    recent = df.tail(100)

    df["category"] = [classify_category(row, recent) for _,row in df.iterrows()]
    df["explanation"] = [explain(row, row["anomaly_score"]) for _,row in df.iterrows()]
    st.session_state.df = df

    # --------------------------------------
    # Metrics
    # --------------------------------------
    total_packets = len(df)
    total_attacks = (df["Prediction"]=="Attack").sum()
    max_risk = df["risk_score"].max()

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Packets", total_packets)
    m2.metric("Detected Attacks", total_attacks)
    m3.metric("Highest Risk", max_risk)

    # --------------------------------------
    # Timeline Chart
    # --------------------------------------
    st.subheader("Traffic Over Time")
    df_time = df.copy()
    df_time["t_min"] = df_time["timestamp"].dt.floor("T")
    timeline = df_time.groupby("t_min").agg(count=("timestamp","count")).reset_index()

    line_chart = alt.Chart(timeline).mark_line(point=True).encode(
        x="t_min", y="count"
    )
    st.altair_chart(line_chart, use_container_width=True)

    # --------------------------------------
    # Map
    # --------------------------------------
    if show_map:
        st.subheader("Geo Map of Source IPs")
        lat, lon = [], []
        for ip in df["src_ip"]:
            prefix = ".".join(ip.split(".")[:3])
            loc = st.session_state.geo_map.get(prefix, (20.5937, 78.9629))
            lat.append(loc[0])
            lon.append(loc[1])
        map_df = pd.DataFrame({"lat":lat,"lon":lon})
        st.map(map_df)

    # --------------------------------------
    # Display table with colors
    # --------------------------------------
    st.subheader("Detection Results")
    show_cols = ["timestamp","src_ip","dst_ip","port","packet_size","Prediction","risk_score","category","explanation"]
    styled = df[show_cols].style.apply(
        lambda r: ["background-color:#ffcccc" if r["Prediction"]=="Attack" else "background-color:#ccffdd"]*len(r),
        axis=1
    )
    st.dataframe(styled, height=350)

    # --------------------------------------
    # Alerts
    # --------------------------------------
    st.subheader("⚠️ Alerts")
    attacks = df[df["Prediction"]=="Attack"].sort_values("risk_score", ascending=False)
    for _,row in attacks.iterrows():
        st.error(f"🚨 {row['category']} | {row['src_ip']} → {row['dst_ip']} | "
                 f"Port {row['port']} | Risk {row['risk_score']} | {row['explanation']}")

    # --------------------------------------
    # Download CSV
    # --------------------------------------
    if not attacks.empty:
        st.download_button(
            "Download Attack Logs",
            attacks.to_csv(index=False),
            "attack_logs.csv",
            "text/csv"
        )

else:
    st.info("No packets yet — generate or upload some!")
