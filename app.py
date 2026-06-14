import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


st.set_page_config(
    page_title="AI Smart Home Energy Management System",
    page_icon="⚡",
    layout="wide",
)


def load_tensorflow():
    try:
        from tensorflow.keras.layers import LSTM, Dense
        from tensorflow.keras.models import Sequential

        return Sequential, LSTM, Dense
    except Exception:
        return None, None, None


def prepare_time_features(frame, time_column):
    data = frame.copy()
    data[time_column] = pd.to_datetime(data[time_column], errors="coerce")
    data = data.dropna(subset=[time_column]).sort_values(time_column)
    data["hour"] = data[time_column].dt.hour
    data["day_of_week"] = data[time_column].dt.dayofweek
    data["month"] = data[time_column].dt.month
    data["is_weekend"] = data["day_of_week"].isin([5, 6]).astype(int)
    return data


def clean_numeric_data(data, columns):
    result = data.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result[columns] = result[columns].interpolate().bfill().ffill()
    return result


def make_supervised_series(values, window_size=6):
    x_values, y_values = [], []
    for index in range(window_size, len(values)):
        x_values.append(values[index - window_size : index])
        y_values.append(values[index])
    return np.array(x_values), np.array(y_values)


def train_lstm(data, target_column):
    Sequential, LSTM, Dense = load_tensorflow()
    if Sequential is None:
        return None

    if len(data) < 40:
        return None

    scaler = MinMaxScaler()
    values = scaler.fit_transform(data[[target_column]]).reshape(-1)
    window_size = min(12, max(3, len(values) // 10))
    x_values, y_values = make_supervised_series(values, window_size)

    if len(x_values) < 20:
        return None

    split_index = int(len(x_values) * 0.8)
    x_train, x_test = x_values[:split_index], x_values[split_index:]
    y_train, y_test = y_values[:split_index], y_values[split_index:]

    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    model = Sequential(
        [
            LSTM(32, activation="tanh", input_shape=(window_size, 1)),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=15, batch_size=8, verbose=0)

    predictions = model.predict(x_test, verbose=0)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)
    predicted = scaler.inverse_transform(predictions).reshape(-1)

    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
        "actual": actual,
        "predicted": predicted,
    }


def train_classical_models(data, feature_columns, target_column):
    x_data = data[feature_columns]
    y_data = data[target_column]

    if len(data) < 10:
        return {}, pd.DataFrame()

    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.25, random_state=42, shuffle=False
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42),
    }

    results = {}
    comparison = pd.DataFrame({"Actual": y_test.reset_index(drop=True)})

    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        results[name] = {
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2 Score": r2_score(y_test, predictions),
        }
        comparison[name] = predictions

    return results, comparison


def create_recommendations(data, total_column, appliance_columns):
    recommendations = []
    peak_threshold = data[total_column].quantile(0.85)
    peak_rows = data[data[total_column] >= peak_threshold]

    if not peak_rows.empty:
        recommendations.append(
            "High peak usage detected. Shift flexible loads like washing machine or charging to non-peak hours."
        )

    if appliance_columns:
        appliance_totals = data[appliance_columns].sum().sort_values(ascending=False)
        top_appliance = appliance_totals.index[0]
        top_share = appliance_totals.iloc[0] / appliance_totals.sum()

        recommendations.append(
            f"{top_appliance} is the highest energy-consuming device. Monitor its runtime and avoid unnecessary operation."
        )

        if top_share > 0.45:
            recommendations.append(
                f"{top_appliance} contributes more than 45% of appliance energy use. This is a strong optimization target."
            )

    anomaly_count = int(data.get("anomaly", pd.Series(dtype=int)).eq("Anomaly").sum())
    if anomaly_count:
        recommendations.append(
            f"{anomaly_count} abnormal consumption points were found. Check those timestamps for faulty or unattended devices."
        )

    if not recommendations:
        recommendations.append(
            "Energy usage looks stable. Continue monitoring daily and compare appliance-level trends."
        )

    return recommendations


st.title("AI-Based Smart Home Energy Management System")
st.caption("Upload a smart home energy dataset and analyze prediction, patterns, anomalies, and recommendations.")

uploaded_file = st.sidebar.file_uploader("Upload energy dataset CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload your CSV dataset, or use the sample file included in the project folder.")
    data = pd.read_csv("sample_energy_data.csv")
else:
    data = pd.read_csv(uploaded_file)

if data.empty:
    st.error("The dataset is empty. Please upload a valid CSV file.")
    st.stop()

columns = data.columns.tolist()
time_guess = next((col for col in columns if "time" in col.lower() or "date" in col.lower()), columns[0])
numeric_candidates = data.select_dtypes(include=np.number).columns.tolist()

st.sidebar.header("Dataset Columns")
time_column = st.sidebar.selectbox("Timestamp column", columns, index=columns.index(time_guess))

if not numeric_candidates:
    st.error("Your dataset must contain at least one numeric energy column.")
    st.stop()

total_guess = next(
    (
        col
        for col in numeric_candidates
        if "total" in col.lower() or "energy" in col.lower() or "power" in col.lower()
    ),
    numeric_candidates[0],
)
total_column = st.sidebar.selectbox(
    "Total energy column",
    numeric_candidates,
    index=numeric_candidates.index(total_guess),
)

default_appliances = [col for col in numeric_candidates if col != total_column]
appliance_columns = st.sidebar.multiselect(
    "Appliance/device columns",
    numeric_candidates,
    default=default_appliances[: min(6, len(default_appliances))],
)

analysis_columns = list(dict.fromkeys([total_column] + appliance_columns))
data = prepare_time_features(data, time_column)
data = clean_numeric_data(data, analysis_columns)

feature_columns = ["hour", "day_of_week", "month", "is_weekend"] + appliance_columns

tab_overview, tab_prediction, tab_patterns, tab_anomalies, tab_recommendations = st.tabs(
    ["Overview", "Prediction", "Behavior Patterns", "Anomalies", "Recommendations"]
)

with tab_overview:
    st.subheader("Dataset Preview")
    st.dataframe(data.head(20), use_container_width=True)

    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Rows", f"{len(data):,}")
    metric_b.metric("Average Energy", f"{data[total_column].mean():.2f}")
    metric_c.metric("Peak Energy", f"{data[total_column].max():.2f}")

    st.plotly_chart(
        px.line(data, x=time_column, y=total_column, title="Total Energy Consumption Over Time"),
        use_container_width=True,
    )

    if appliance_columns:
        appliance_usage = data[appliance_columns].sum().reset_index()
        appliance_usage.columns = ["Appliance", "Energy"]
        st.plotly_chart(
            px.bar(appliance_usage, x="Appliance", y="Energy", title="Appliance-Level Energy Usage"),
            use_container_width=True,
        )

with tab_prediction:
    st.subheader("Energy Consumption Prediction")
    classical_results, comparison = train_classical_models(data, feature_columns, total_column)

    if classical_results:
        st.dataframe(pd.DataFrame(classical_results).T, use_container_width=True)
        st.plotly_chart(
            px.line(comparison, title="Actual vs Predicted Energy Consumption"),
            use_container_width=True,
        )
    else:
        st.warning("Add more rows to train prediction models.")

    with st.spinner("Training LSTM model..."):
        lstm_result = train_lstm(data, total_column)

    if lstm_result:
        st.write("LSTM Results")
        st.dataframe(
            pd.DataFrame(
                {
                    "MAE": [lstm_result["mae"]],
                    "RMSE": [lstm_result["rmse"]],
                    "R2 Score": [lstm_result["r2"]],
                },
                index=["LSTM"],
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            px.line(
                pd.DataFrame(
                    {
                        "Actual": lstm_result["actual"],
                        "LSTM Predicted": lstm_result["predicted"],
                    }
                ),
                title="LSTM Actual vs Predicted Energy Consumption",
            ),
            use_container_width=True,
        )
    else:
        st.info("LSTM is skipped when TensorFlow is unavailable or the dataset is too small.")

with tab_patterns:
    st.subheader("User Behavior Analysis With K-Means")
    cluster_features = data[feature_columns + [total_column]].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_features)
    cluster_count = st.slider("Number of behavior clusters", 2, 5, 3)
    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    data["behavior_cluster"] = kmeans.fit_predict(scaled)

    st.plotly_chart(
        px.scatter(
            data,
            x="hour",
            y=total_column,
            color=data["behavior_cluster"].astype(str),
            title="Consumption Behavior Clusters",
            labels={"color": "Cluster"},
        ),
        use_container_width=True,
    )
    st.dataframe(
        data.groupby("behavior_cluster")[analysis_columns + ["hour"]].mean().round(3),
        use_container_width=True,
    )

with tab_anomalies:
    st.subheader("Anomaly Detection With Isolation Forest")
    anomaly_features = data[feature_columns + [total_column]].copy()
    contamination = st.slider("Expected anomaly percentage", 1, 20, 5) / 100
    detector = IsolationForest(contamination=contamination, random_state=42)
    predictions = detector.fit_predict(anomaly_features)
    data["anomaly"] = np.where(predictions == -1, "Anomaly", "Normal")

    st.plotly_chart(
        px.scatter(
            data,
            x=time_column,
            y=total_column,
            color="anomaly",
            title="Detected Energy Usage Anomalies",
            color_discrete_map={"Normal": "#1f77b4", "Anomaly": "#d62728"},
        ),
        use_container_width=True,
    )
    st.dataframe(data[data["anomaly"] == "Anomaly"], use_container_width=True)

with tab_recommendations:
    st.subheader("Energy-Saving Recommendations")
    if "anomaly" not in data.columns:
        detector = IsolationForest(contamination=0.05, random_state=42)
        predictions = detector.fit_predict(data[feature_columns + [total_column]])
        data["anomaly"] = np.where(predictions == -1, "Anomaly", "Normal")

    for recommendation in create_recommendations(data, total_column, appliance_columns):
        st.success(recommendation)

    st.download_button(
        "Download analyzed dataset",
        data.to_csv(index=False).encode("utf-8"),
        file_name="analyzed_energy_dataset.csv",
        mime="text/csv",
    )

