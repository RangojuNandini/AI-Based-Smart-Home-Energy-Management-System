# Dataset Guide

The dashboard accepts a CSV file as input. The dataset can be from a public source or manually prepared for demonstration.

## Required Columns

Your CSV should contain:

- `timestamp`: Date and time of the reading
- `total_energy_kwh`: Total home energy consumption
- Appliance columns: Energy used by each device

Recommended column names:

```csv
timestamp,total_energy_kwh,fridge_kwh,ac_kwh,washing_machine_kwh,lights_kwh,fan_kwh
```

## Accepted Format

- Timestamp values should look like `2026-01-01 10:00:00`
- Energy values should be numeric
- Missing numeric values are automatically handled by interpolation
- Appliance columns are optional, but they improve recommendations

## Public Dataset Options

- REFIT Smart Home Dataset
- UK-DALE Dataset
- REDD Dataset
- UCI Individual Household Electric Power Consumption Dataset

## For Project Demo

Use `sample_energy_data.csv` first. After confirming the dashboard works, upload your real dataset using the sidebar file uploader.

