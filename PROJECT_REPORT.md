# AI-Based Smart Home Energy Management System

## Abstract

This project presents a software-based AI-driven Smart Home Energy Management System that analyzes appliance-level time-series energy data. The system predicts energy consumption, detects abnormal usage, identifies user behavior patterns, and provides energy-saving recommendations through an interactive dashboard.

## Problem Statement

Smart homes contain multiple electrical appliances that consume energy at different times and in different usage patterns. Without intelligent monitoring, users may not know which devices cause peak consumption or abnormal usage. The goal of this project is to build an AI-based system that accepts household energy datasets and helps users understand, predict, and optimize energy consumption.

## Objectives

- Accept smart home energy datasets as CSV input.
- Visualize total and appliance-level energy usage.
- Predict future energy consumption using machine learning and deep learning.
- Compare Linear Regression, Random Forest, and LSTM prediction models.
- Detect abnormal energy usage using Isolation Forest.
- Identify user behavior patterns using K-Means clustering.
- Generate practical energy-saving recommendations.

## Proposed System

The proposed system is a Streamlit-based dashboard. The user uploads a CSV dataset containing timestamp, total energy consumption, and appliance-level readings. The system preprocesses the data, extracts time-based features, trains prediction models, performs clustering and anomaly detection, and displays the results through charts and tables.

## Methodology

1. Data Collection: The system accepts appliance-level energy data in CSV format.
2. Data Preprocessing: Missing values are handled, timestamps are converted, and time features such as hour, day of week, month, and weekend status are extracted.
3. Prediction: Linear Regression and Random Forest are used as baseline models. LSTM is used for time-series prediction when TensorFlow is available.
4. Clustering: K-Means groups similar energy usage patterns to understand user behavior.
5. Anomaly Detection: Isolation Forest identifies unusual energy consumption points.
6. Recommendation: Rule-based recommendations are generated from peak usage, appliance contribution, and detected anomalies.

## Algorithms Used

- Linear Regression: Baseline model for energy prediction.
- Random Forest Regressor: Non-linear machine learning model for prediction.
- LSTM: Deep learning model for time-series forecasting.
- K-Means Clustering: Groups similar consumption behavior.
- Isolation Forest: Detects abnormal or suspicious energy consumption.

## Tools And Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- TensorFlow/Keras
- Plotly

## Expected Output

- Energy consumption trend graph
- Appliance-level usage chart
- Prediction model performance table
- Actual vs predicted energy graph
- Behavior cluster visualization
- Anomaly detection graph
- Energy-saving recommendations
- Downloadable analyzed dataset

## Advantages

- Software-only and cost-effective
- Works with uploaded datasets
- Easy to demonstrate
- No hardware dependency
- Supports prediction, clustering, anomaly detection, and recommendations

## Conclusion

The project provides an AI-based approach for smart home energy management using dataset-driven analysis. By combining prediction, anomaly detection, clustering, and recommendations, the system helps users understand energy usage and make better energy-saving decisions.

