
## Overview

Connected vehicles continuously generate large volumes of telemetry data such as speed, engine temperature, battery health, engine load, acceleration, and diagnostic information. One of the biggest challenges in the automotive industry is that every manufacturer exposes this data differently, making it difficult to build a single analytics platform that works across multiple OEMs.

This project is an industry-inspired data science application that demonstrates how a connected vehicle platform can standardize telemetry data, engineer meaningful features, detect abnormal vehicle behaviour using machine learning, and provide actionable insights through an interactive dashboard.

The project focuses on solving real-world fleet analytics problems rather than building a generic machine learning model.

---

# Problem Statement

Fleet operators receive telemetry from vehicles manufactured by different OEMs. Each manufacturer follows its own data schema, naming conventions, communication protocols, and APIs.

Apart from schema differences, real-world telemetry also contains missing values, network interruptions, noisy sensor readings, and inconsistent sampling frequencies.

Without proper preprocessing, these issues make it difficult to build reliable predictive maintenance or fleet monitoring systems.

This project demonstrates how these challenges can be addressed using data preprocessing, feature engineering, and machine learning.

---

# How This Project Addresses Motorq's Challenges

### 1. Multi-OEM Data Standardization

Different manufacturers expose the same information using different formats.

This project normalizes raw telemetry into a common schema containing:

- Vehicle Speed
- Engine Load
- Battery State of Health
- Component Temperature
- G-Force
- Vehicle Identification

This allows downstream analytics to work independently of the vehicle manufacturer.

---

### 2. Handling Missing Telemetry

Vehicle data is often affected by network interruptions and missing packets.

The project identifies missing values, marks imputed observations, and restores missing telemetry using interpolation so that machine learning models can operate on continuous data.

---

### 3. Feature Engineering

Raw telemetry rarely contains enough information for anomaly detection.

Additional features are generated, including:

- Rolling mean speed
- Rolling standard deviation
- Temperature gradient
- Engine load trend
- Battery health change
- Rolling G-force
- Overspeed events
- Harsh braking events
- Harsh acceleration events
- Interaction features between temperature, engine load, and battery health

These engineered features provide a better representation of vehicle behaviour than raw telemetry alone.

---

### 4. Machine Learning-Based Anomaly Detection

Traditional monitoring systems depend on manually defined thresholds.

Instead, this project uses unsupervised machine learning to learn normal vehicle behaviour directly from telemetry.

The project benchmarks multiple anomaly detection algorithms:

- Isolation Forest
- Local Outlier Factor
- One-Class SVM
- DBSCAN

Isolation Forest is used as the primary model because of its scalability and effectiveness on high-dimensional telemetry data.

---

### 5. Explainable Fleet Analytics

Detecting anomalies alone is not sufficient.

For every anomalous vehicle, the platform identifies possible contributing factors such as:

- High engine temperature
- High engine load
- Battery degradation
- Aggressive driving behaviour
- Network instability

The dashboard also generates maintenance recommendations that can assist fleet operators in prioritizing inspections.

---

# Project Workflow

```
Vehicle Telemetry
        │
        ▼
Schema Normalization
        │
        ▼
Data Cleaning
        │
        ▼
Missing Value Imputation
        │
        ▼
Feature Engineering
        │
        ▼
Feature Scaling
        │
        ▼
Machine Learning
        │
        ▼
Anomaly Detection
        │
        ▼
Fleet Analytics Dashboard
```

---

# Dashboard Features

The dashboard provides:

- Fleet Health Score
- Vehicle Risk Ranking
- OEM-wise telemetry analysis
- Battery health monitoring
- Temperature monitoring
- Machine learning model comparison
- Anomaly confidence scores
- Root cause analysis
- Maintenance recommendations

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

Machine Learning Algorithms:

- Isolation Forest
- Local Outlier Factor
- One-Class SVM
- DBSCAN

---

# Applications

This project demonstrates concepts that are applicable in:

- Fleet Management
- Connected Vehicle Analytics
- Predictive Maintenance
- Usage-Based Insurance
- Vehicle Health Monitoring
- Automotive Data Science

---

# Future Improvements

Some possible extensions include:

- Live telemetry ingestion using MQTT or Kafka
- Time-series forecasting for predictive maintenance
- Cloud deployment
- REST APIs using FastAPI
- Integration with cloud data warehouses
- Deep learning-based anomaly detection

---

# Disclaimer

This is an independent academic and portfolio project inspired by challenges commonly encountered in connected vehicle analytics. It is not affiliated with or endorsed by Motorq.
