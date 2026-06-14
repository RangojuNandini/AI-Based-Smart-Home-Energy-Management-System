# AI-Based Smart Home Energy Management System

This project is a software-based Smart Home Energy Management System (HEMS). It accepts a home energy dataset as CSV input, analyzes appliance-level energy usage, predicts future consumption, detects abnormal usage, groups consumption behavior, and generates energy-saving recommendations.

## What Dataset To Give As Input

Use a `.csv` file with at least:

- A timestamp/date-time column
- One total energy consumption column
- Optional appliance/device columns such as fridge, AC, washing machine, lights, fan, etc.

Example:

```csv
timestamp,total_energy_kwh,fridge_kwh,ac_kwh,washing_machine_kwh,lights_kwh
2026-01-01 00:00:00,1.42,0.22,0.85,0.00,0.12
2026-01-01 01:00:00,1.10,0.20,0.55,0.00,0.15
```

Good public datasets for this project:

- REFIT Smart Home Dataset
- UK-DALE Dataset
- REDD Dataset
- UCI Individual Household Electric Power Consumption Dataset

If those are difficult to prepare, you can use the included `sample_energy_data.csv` first.

## Features

- CSV dataset upload
- Energy trend visualization
- Appliance-level usage breakdown
- Linear Regression prediction
- Random Forest prediction
- LSTM prediction when TensorFlow is installed
- K-Means user behavior clustering
- Isolation Forest anomaly detection
- Rule-based energy-saving recommendations

## Run The App

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the dashboard:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal.

