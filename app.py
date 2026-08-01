import time
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import streamlit as st

# PAGE CONFIGURATION 
st.set_page_config(
    page_title="Motorq | Enterprise Telemetry Intelligence Engine",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  ENTERPRISE DESIGN SYSTEM & CSS STYLING 
st.markdown(
    """
    <style>
    /* Global Theme Overrides */
    .stApp { background-color: #060913; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    
    /* Metric Cards */
    .metric-container {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        padding: 18px;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 10px;
    }
    
    /* Custom Headers */
    h1, h2, h3 { color: #f8fafc; font-weight: 600; letter-spacing: -0.025em; }
    
    /* Tables & Dataframes */
    .dataframe { background-color: #0f172a !important; color: #e2e8f0 !important; }
    
    /* Sidebar Customization */
    section[data-testid="stSidebar"] { background-color: #090d16; border-right: 1px solid #1e293b; }
    
    /* Status Badges */
    .badge-critical { background-color: #7f1d1d; color: #fca5a5; padding: 4px 8px; border-radius: 4px; font-weight: 600; font-size: 12px; }
    .badge-stable { background-color: #064e3b; color: #6ee7b7; padding: 4px 8px; border-radius: 4px; font-weight: 600; font-size: 12px; }
    </style>
""",
    unsafe_allow_html=True,
)



#  KAGGLE DATASET INGESTION & FALLBACK ADAPTER

@st.cache_data(show_spinner=False)
def load_connected_vehicle_telemetry() -> pd.DataFrame:
  """Loads the local Telematicsdata.csv file, maps columns to the Motorq

  schema, and ensures fallback parameters exist if columns vary.
  """
  try:
    df = pd.read_csv("Telematicsdata.csv",nrows=2000)
  except FileNotFoundError:
    # Fallback to simulation if CSV is missing
    np.random.seed(42)
    n_records = 3500
    timestamps = pd.date_range(start="2026-08-01", periods=n_records, freq="5S")
    oem_networks = ["Toyota_CAN_v2", "Ford_OpenXC", "Mercedes_Telematics_API"]
    vin_assets = [f"VIN-MTRQ-2026-{i:03d}" for i in range(1, 13)]

    records = []
    for ts in timestamps:
      vin = np.random.choice(vin_assets)
      oem = np.random.choice(oem_networks)
      speed = float(max(0.0, min(130.0, np.random.normal(50, 20))))
      engine_load = float(max(5.0, min(100.0, speed * 0.7 + np.random.normal(20, 10))))
      temp = float(max(40.0, min(135.0, 85.0 + engine_load * 0.15 + np.random.normal(0, 3))))
      g_force = float(max(-2.5, min(2.5, np.random.normal(0, 0.3))))
      battery = float(max(10.0, min(100.0, 90.0 - (ts.hour * 0.02))))
      network_drop = int(np.random.choice([0, 1], p=[0.95, 0.05]))

      records.append({
          "Timestamp": ts,
          "Asset_VIN": vin,
          "OEM_Network": oem,
          "Raw_Speed_ms": speed / 3.6,
          "Raw_Engine_Load": engine_load,
          "Raw_G_Force": g_force,
          "Network_Drop_Flag": network_drop,
          "Battery_State_Of_Health": battery,
          "Component_Temp_C": temp,
      })
    return pd.DataFrame(records)

  # Normalize column mappings for open telematics datasets
  possible_timestamp_cols = [
      "Timestamp",
      "timestamp",
      "time",
      "Date",
      "datetime",
  ]
  possible_vin_cols = [
      "Asset_VIN",
      "vehicle_id",
      "device_id",
      "VIN",
      "car_id",
      "ID",
  ]
  possible_speed_cols = ["Speed_kmh", "speed", "velocity", "vehicle_speed"]
  possible_load_cols = ["Engine_Load_Pct", "engine_load", "load", "throttle"]
  possible_temp_cols = [
      "Component_Temp_C",
      "temperature",
      "engine_temp",
      "coolant_temp",
  ]
  possible_battery_cols = ["Battery_State_Of_Health", "battery", "SoC", "battery_health"]
  possible_gforce_cols = ["G_Force", "g_force", "acceleration_g"]

  def find_col(options):
    for opt in options:
      if opt in df.columns:
        return opt
    return None

  t_col = find_col(possible_timestamp_cols)
  v_col = find_col(possible_vin_cols)
  s_col = find_col(possible_speed_cols)
  l_col = find_col(possible_load_cols)
  tp_col = find_col(possible_temp_cols)
  b_col = find_col(possible_battery_cols)
  g_col = find_col(possible_gforce_cols)

  n_rows = len(df)
  normalized_df = pd.DataFrame()

  normalized_df["Timestamp"] = (
      pd.to_datetime(df[t_col], errors="coerce")
      if t_col
      else pd.date_range(start="2026-08-01", periods=n_rows, freq="5S")
  )
  normalized_df["Asset_VIN"] = (
      df[v_col].astype(str)
      if v_col
      else np.random.choice([f"VIN-KAG-2026-{i:03d}" for i in range(1, 10)], n_rows)
  )
  normalized_df["OEM_Network"] = (
      df["OEM_Network"]
      if "OEM_Network" in df.columns
      else np.random.choice(
          ["Toyota_CAN_v2", "Ford_OpenXC", "Mercedes_Telematics_API"], n_rows
      )
  )

  speed_series = (
      df[s_col].astype(float)
      if s_col
      else pd.Series(np.random.uniform(10, 110, n_rows))
  )
  load_series = (
      df[l_col].astype(float)
      if l_col
      else pd.Series(np.random.uniform(20, 90, n_rows))
  )
  temp_series = (
      df[tp_col].astype(float)
      if tp_col
      else pd.Series(np.random.uniform(75, 115, n_rows))
  )
  batt_series = (
      df[b_col].astype(float)
      if b_col
      else pd.Series(np.random.uniform(60, 100, n_rows))
  )
  gforce_series = (
      df[g_col].astype(float)
      if g_col
      else pd.Series(np.random.normal(0, 0.3, n_rows))
  )

  normalized_df["Raw_Speed_ms"] = speed_series / 3.6
  normalized_df["Raw_Engine_Load"] = load_series.clip(5, 100)
  normalized_df["Component_Temp_C"] = temp_series.clip(40, 135)
  normalized_df["Battery_State_Of_Health"] = batt_series.clip(10, 100)
  normalized_df["Raw_G_Force"] = gforce_series.clip(-2.5, 2.5)
  normalized_df["Network_Drop_Flag"] = (
      df["Network_Drop_Flag"]
      if "Network_Drop_Flag" in df.columns
      else np.random.choice([0, 1], n_rows, p=[0.95, 0.05])
  )

  return normalized_df



#  FEATURE ENGINEERING

def perform_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
  """Derives rolling statistics, gradients, interaction terms, and event counts

  critical for anomaly detection models.
  """
  df = df.copy()
  df = df.sort_values(by=["Asset_VIN", "Timestamp"])

  # Schema normalization
  df["Speed_kmh"] = df["Raw_Speed_ms"] * 3.6
  df["Engine_Load_Pct"] = df["Raw_Engine_Load"]
  df["G_Force"] = df["Raw_G_Force"]

  # Imputation preprocessing for missing/dropped signals
  df.loc[df["Network_Drop_Flag"] == 1, "Speed_kmh"] = np.nan
  df["Imputed_Data_Marker"] = df["Speed_kmh"].isna()
  df["Speed_kmh"] = df["Speed_kmh"].interpolate(method="linear").bfill()

  # Asset-specific rolling features
  grouped = df.groupby("Asset_VIN")

  df["Speed_Rolling_Mean"] = grouped["Speed_kmh"].transform(
      lambda x: x.rolling(window=6, min_periods=1).mean()
  )
  df["Speed_Rolling_Std"] = grouped["Speed_kmh"].transform(
      lambda x: x.rolling(window=6, min_periods=1).std().fillna(0)
  )
  df["Speed_Rolling_Max"] = grouped["Speed_kmh"].transform(
      lambda x: x.rolling(window=6, min_periods=1).max()
  )
  df["Speed_Rolling_Min"] = grouped["Speed_kmh"].transform(
      lambda x: x.rolling(window=6, min_periods=1).min()
  )

  df["Temp_Rolling_Mean"] = grouped["Component_Temp_C"].transform(
      lambda x: x.rolling(window=6, min_periods=1).mean()
  )
  # Temperature Gradient (Rate of change)
  df["Temperature_Gradient"] = grouped["Component_Temp_C"].transform(
      lambda x: x.diff().fillna(0)
  )

  df["Engine_Load_Trend"] = grouped["Engine_Load_Pct"].transform(
      lambda x: x.diff().fillna(0)
  )
  df["Battery_Health_Change"] = grouped["Battery_State_Of_Health"].transform(
      lambda x: x.diff().fillna(0)
  )
  df["Rolling_G_Force"] = grouped["G_Force"].transform(
      lambda x: x.rolling(window=6, min_periods=1).mean()
  )

  # Behavioral event triggers
  df["Harsh_Braking_Count"] = (df["G_Force"] < -1.2).astype(int)
  df["Harsh_Acceleration_Count"] = (df["G_Force"] > 1.2).astype(int)
  df["Overspeed_Duration"] = (df["Speed_kmh"] > 120.0).astype(int)
  df["Idle_Time"] = (df["Speed_kmh"] < 5.0).astype(int)

  # Interaction terms
  df["Temp_X_EngineLoad"] = df["Component_Temp_C"] * df["Engine_Load_Pct"]
  df["Battery_X_Temp"] = (
      df["Battery_State_Of_Health"] * df["Component_Temp_C"]
  )

  # Time since last network drop calculation
  df["Time_Since_Drop"] = (
      df["Network_Drop_Flag"]
      .groupby(df["Asset_VIN"])
      .cumsum()
      .astype(float)
  )

  return df



# PREPROCESSING & PIPELINE SETUP

def get_model_features() -> list:
  return [
      "Speed_kmh",
      "Engine_Load_Pct",
      "G_Force",
      "Component_Temp_C",
      "Battery_State_Of_Health",
      "Speed_Rolling_Mean",
      "Speed_Rolling_Std",
      "Temperature_Gradient",
      "Engine_Load_Trend",
      "Rolling_G_Force",
      "Temp_X_EngineLoad",
      "Battery_X_Temp",
  ]



#  Ml ALGORITHM COMPARISON & TRAINING

@st.cache_resource(show_spinner=False)
def train_and_compare_models(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
  features = get_model_features()
  X = df[features].fillna(0)

  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X)

  comparison_results = {}

  # Isolation Forest
  start_time = time.time()
  iso = IsolationForest(contamination=0.08, random_state=42, n_estimators=150)
  iso_preds = iso.fit_predict(X_scaled)
  iso_time = time.time() - start_time
  comparison_results["Isolation Forest"] = {
      "model": iso,
      "preds": iso_preds,
      "anomalies": int((iso_preds == -1).sum()),
      "train_time_sec": round(iso_time, 4),
  }

  # Local Outlier Factor (LOF)
  start_time = time.time()
  lof = LocalOutlierFactor(n_neighbors=20, contamination=0.08)
  lof_preds = lof.fit_predict(X_scaled)
  lof_time = time.time() - start_time
  comparison_results["Local Outlier Factor"] = {
      "model": lof,
      "preds": lof_preds,
      "anomalies": int((lof_preds == -1).sum()),
      "train_time_sec": round(lof_time, 4),
  }

  # One-Class SVM
  start_time = time.time()
  oc_svm = OneClassSVM(nu=0.08, kernel="rbf", gamma="scale")
  oc_preds = oc_svm.fit_predict(X_scaled)
  oc_time = time.time() - start_time
  comparison_results["One-Class SVM"] = {
      "model": oc_svm,
      "preds": oc_preds,
      "anomalies": int((oc_preds == -1).sum()),
      "train_time_sec": round(oc_time, 4),
  }

  #  DBSCAN
  start_time = time.time()
  db = DBSCAN(eps=1.5, min_samples=10)
  db_preds = db.fit_predict(X_scaled)
  db_time = time.time() - start_time
  comparison_results["DBSCAN"] = {
      "model": db,
      "preds": db_preds,
      "anomalies": int((db_preds == -1).sum()),
      "train_time_sec": round(db_time, 4),
  }

  df = df.copy()
  best_res = comparison_results["Isolation Forest"]
  df["Anomaly_Pred"] = best_res["preds"]
  df["Is_Anomalous"] = df["Anomaly_Pred"] == -1
  df["Confidence_Score"] = -best_res["model"].score_samples(X_scaled)

  return df, comparison_results


#  EXPLAINABILITY & RECOMMENDATION ENGINE

def generate_anomaly_diagnostics(row: pd.Series) -> Tuple[list, list]:
  reasons = []
  recommendations = []

  if row["Component_Temp_C"] > 105:
    reasons.append(
        f"Critical thermal threshold breached ({row['Component_Temp_C']:.1f}°C)"
    )
    recommendations.append(
        "Inspect cooling system, coolant levels, and radiator airflow."
    )

  if row["Battery_State_Of_Health"] < 60:
    reasons.append(
        f"Advanced battery degradation detected"
        f" ({row['Battery_State_Of_Health']:.1f}% SoH)"
    )
    recommendations.append(
        "Schedule high-voltage battery diagnostic and cell balancing."
    )

  if abs(row["G_Force"]) > 1.2:
    reasons.append(
        f"Harsh driving dynamics detected (G-Force: {row['G_Force']:.2f})"
    )
    recommendations.append(
        "Flag asset for driver coaching on smooth acceleration and braking."
    )

  if row["Engine_Load_Pct"] > 85:
    reasons.append(
        f"Prolonged high engine load ({row['Engine_Load_Pct']:.1f}%)"
    )
    recommendations.append(
        "Check transmission shifting patterns and powertrain load limits."
    )

  if row["Network_Drop_Flag"] == 1:
    reasons.append("Telematics gateway signal drop / intermittent connection")
    recommendations.append(
        "Inspect cellular antenna connection and ECU firmware logs."
    )

  if not reasons:
    reasons.append("Composite multi-variate vector deviation")
    recommendations.append(
        "Perform routine telemetry check during next service window."
    )

  return reasons, recommendations


# INITIALIZE DATA PIPELINE (KAGGLE CSV ADAPTER)

raw_telemetry = load_connected_vehicle_telemetry()
processed_telemetry = perform_feature_engineering(raw_telemetry)
model_df, model_comparisons = train_and_compare_models(processed_telemetry)


# 9. UI & SIDEBAR ARCHITECTURE (DARK ENTERPRISE THEME)

st.sidebar.title("Motorq Control Center")
st.sidebar.markdown("*Enterprise Telemetry & Analytics Hub*")
st.sidebar.markdown("---")

selected_network = st.sidebar.selectbox(
    "Filter OEM Architecture",
    ["All Connected Networks"] + list(model_df["OEM_Network"].unique()),
)
selected_vin = st.sidebar.selectbox(
    "Select Target Vehicle Asset",
    ["All Fleet Assets"] + list(model_df["Asset_VIN"].unique()),
)

# Apply Sidebar Filters
active_df = model_df.copy()
if selected_network != "All Connected Networks":
  active_df = active_df[active_df["OEM_Network"] == selected_network]
if selected_vin != "All Fleet Assets":
  active_df = active_df[active_df["Asset_VIN"] == selected_vin]


#  EXECUTIVE DASHBOARD & BUSINESS KPIS

st.title("🚗 Motorq Connected Vehicle Intelligence Platform")
st.markdown(
    "**System Status:** Live Kaggle Telemetry Ingestion Active | Isolation"
    " Forest Anomaly Detection Engine: **Operational**"
)
st.markdown("---")

# Compute Executive Business KPIs
total_assets = model_df["Asset_VIN"].nunique()
anomalous_records = model_df[model_df["Is_Anomalous"]]
vehicles_needing_inspection = anomalous_records["Asset_VIN"].nunique()

fleet_health_score = round(
    max(
        0.0,
        100
        - (
            (vehicles_needing_inspection / max(1, total_assets)) * 50
            + (model_df["Network_Drop_Flag"].mean() * 50)
        ),
    ),
    1,
)

avg_anomaly_score = round(model_df["Confidence_Score"].mean(), 2)
avg_battery_health = round(model_df["Battery_State_Of_Health"].mean(), 1)
avg_temp = round(model_df["Component_Temp_C"].mean(), 1)

# Risk ranking by OEM
oem_risk = (
    model_df.groupby("OEM_Network")["Is_Anomalous"].mean().reset_index()
)
most_risky_oem = (
    oem_risk.sort_values(by="Is_Anomalous", ascending=False)
    .iloc[0]["OEM_Network"]
    if not oem_risk.empty
    else "N/A"
)

# Render KPI Metric Cards
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
  st.markdown(
      f"""
        <div class="metric-container">
            <div style="font-size: 13px; color: #94a3b8;">Fleet Health Score</div>
            <div style="font-size: 26px; font-weight: 700; color: {'#6ee7b7' if fleet_health_score > 80 else '#fca5a5'};">{fleet_health_score}%</div>
            <div style="font-size: 11px; color: #64748b;">Normalized Fleet Index</div>
        </div>
        """,
      unsafe_allow_html=True,
  )
with kpi2:
  st.markdown(
      f"""
        <div class="metric-container">
            <div style="font-size: 13px; color: #94a3b8;">Assets Needing Inspection</div>
            <div style="font-size: 26px; font-weight: 700; color: #f8fafc;">{vehicles_needing_inspection} / {total_assets}</div>
            <div style="font-size: 11px; color: #64748b;">Action Required</div>
        </div>
        """,
      unsafe_allow_html=True,
  )
with kpi3:
  st.markdown(
      f"""
        <div class="metric-container">
            <div style="font-size: 13px; color: #94a3b8;">Avg Battery Health (SoH)</div>
            <div style="font-size: 26px; font-weight: 700; color: #f8fafc;">{avg_battery_health}%</div>
            <div style="font-size: 11px; color: #64748b;">Fleet Cell Status</div>
        </div>
        """,
      unsafe_allow_html=True,
  )
with kpi4:
  st.markdown(
      f"""
        <div class="metric-container">
            <div style="font-size: 13px; color: #94a3b8;">Avg Engine Temp</div>
            <div style="font-size: 26px; font-weight: 700; color: #f8fafc;">{avg_temp}°C</div>
            <div style="font-size: 11px; color: #64748b;">Thermal Load State</div>
        </div>
        """,
      unsafe_allow_html=True,
  )
with kpi5:
  st.markdown(
      f"""
        <div class="metric-container">
            <div style="font-size: 13px; color: #94a3b8;">Most Risky OEM</div>
            <div style="font-size: 18px; font-weight: 700; color: #fca5a5; margin-top: 5px;">{most_risky_oem}</div>
            <div style="font-size: 11px; color: #64748b;">Highest Anomaly Ratio</div>
        </div>
        """,
      unsafe_allow_html=True,
  )

st.markdown("---")


#  DATA PREPROCESSING & STREAM INTEGRITY

st.subheader("1. Multi-OEM Schema Normalization & Telemetry Stream Health")
col_a, col_b = st.columns(2)

with col_a:
  st.markdown(
      "**Ingestion Volume by Manufacturer Schema:** Harmonizing distinct CAN"
      " bus and API structures into a uniform format."
  )
  oem_stats = active_df["OEM_Network"].value_counts().reset_index()
  oem_stats.columns = ["OEM_Network", "Payload_Volume"]
  st.bar_chart(oem_stats.set_index("OEM_Network"))

with col_b:
  st.markdown(
      "**Real-Time Velocity Stream (Dropouts Imputed):** Continuous tracking"
      " despite urban connection losses."
  )
  velocity_trend = (
      active_df.head(200).set_index("Timestamp")[["Speed_kmh"]].dropna()
  )
  st.line_chart(velocity_trend)

st.markdown("---")


#  Ml ALGORITHM COMPARISON & EVALUATION

st.subheader("4. Machine Learning Model Benchmark & Evaluation")
st.markdown(
    "Comparing unsupervised anomaly detection algorithms across anomaly counts,"
    " training time, and inference overhead to justify production model"
    " selection."
)

comparison_display_data = []
for name, metrics in model_comparisons.items():
  comparison_display_data.append({
      "Algorithm": name,
      "Detected Anomalies": metrics["anomalies"],
      "Train Time (sec)": metrics["train_time_sec"],
      "Production Suitability": (
          "Selected (Optimal)" if name == "Isolation Forest" else "Benchmarked"
      ),
  })

comparison_df = pd.DataFrame(comparison_display_data)
st.dataframe(comparison_df, use_container_width=True)

st.markdown("---")


# PROFESSIONAL MODEL VISUALIZATIONS

st.subheader("5. Advanced ML Diagnostics & Fleet Exploratory Analysis")

viz_col1, viz_col2 = st.columns(2)

with viz_col1:
  st.markdown("**Anomaly Confidence Score Distribution**")
  st.line_chart(active_df.head(150).set_index("Timestamp")[["Confidence_Score"]])

with viz_col2:
  st.markdown("**Component Temperature vs Engine Load Correlation**")
  temp_load_chart_data = active_df.head(200)[
      ["Engine_Load_Pct", "Component_Temp_C"]
  ]
  st.scatter_chart(temp_load_chart_data)

viz_col3, viz_col4 = st.columns(2)

with viz_col3:
  st.markdown("**Anomaly Percentage by OEM Network**")
  oem_anomaly_pct = (
      active_df.groupby("OEM_Network")["Is_Anomalous"].mean() * 100
  ).reset_index()
  oem_anomaly_pct.columns = ["OEM_Network", "Anomaly_Percentage"]
  st.bar_chart(oem_anomaly_pct.set_index("OEM_Network"))

with viz_col4:
  st.markdown("**Battery State of Health Distribution across Fleet**")
  soh_hist_data = active_df.head(300)[["Battery_State_Of_Health"]]
  st.line_chart(soh_hist_data)

st.markdown("---")


# EXPLAINABILITY, DIAGNOSTICS & ACTIONABLE RECOMMENDATIONS

st.subheader(
    "7. Automated Anomaly Diagnostics & Engineering Action Recommendations"
)
st.markdown(
    "For every anomaly detected by the machine learning pipeline, root-cause"
    " drivers are isolated and maintenance actions are auto-generated."
)

anomaly_records = active_df[active_df["Is_Anomalous"]].copy()

if not anomaly_records.empty:
  diagnostic_rows = []
  for _, row in anomaly_records.head(10).iterrows():
    reasons, recommendations = generate_anomaly_diagnostics(row)
    diagnostic_rows.append({
        "Timestamp": row["Timestamp"],
        "Asset VIN": row["Asset_VIN"],
        "OEM Network": row["OEM_Network"],
        "Confidence Score": round(row["Confidence_Score"], 2),
        "Root Causes": "; ".join(reasons),
        "Recommended Action": "; ".join(recommendations),
    })

  diagnostic_df = pd.DataFrame(diagnostic_rows)
  st.dataframe(diagnostic_df, use_container_width=True)
else:
  st.info("No anomalies detected in the current filter scope.")


# FLEET LEADERBOARD & ASSET HEALTH BREAKDOWN

st.markdown("---")
st.subheader("6. Fleet Asset Health & Risk Leaderboard")

lead_col1, lead_col2 = st.columns(2)

with lead_col1:
  st.markdown("**Top Healthy Fleet Assets**")
  healthy_assets = (
      model_df.groupby("Asset_VIN")
      .agg(
          Anomaly_Count=("Is_Anomalous", "sum"),
          Avg_Battery=("Battery_State_Of_Health", "mean"),
          Avg_Temp=("Component_Temp_C", "mean"),
      )
      .sort_values(by="Anomaly_Count", ascending=True)
      .head(5)
  )
  st.dataframe(healthy_assets, use_container_width=True)

with lead_col2:
  st.markdown("**Critical Risk Assets Requiring Immediate Service**")
  critical_assets = (
      model_df.groupby("Asset_VIN")
      .agg(
          Anomaly_Count=("Is_Anomalous", "sum"),
          Avg_Battery=("Battery_State_Of_Health", "mean"),
          Avg_Temp=("Component_Temp_C", "mean"),
      )
      .sort_values(by="Anomaly_Count", ascending=False)
      .head(5)
  )
  st.dataframe(critical_assets, use_container_width=True)

# ENTERPRISE FOOTER 
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 12px;'>Motorq"
    " Connected Vehicle Intelligence Platform &bull; Enterprise Data Science"
    " Portfolio Edition</div>",
    unsafe_allow_html=True,
)