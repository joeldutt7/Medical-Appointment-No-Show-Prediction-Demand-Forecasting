from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Medical Appointment Analytics",
    page_icon="🏥",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Medical_appointment_data.csv"

CLASSIFICATION_MODEL_PATH = (
    BASE_DIR / "notebooks" / "models" / "no_show_classification_model.pkl"
)
CLASSIFICATION_PREPROCESSOR_PATH = (
    BASE_DIR / "notebooks" / "models" / "classification_preprocessor.pkl"
)
THRESHOLD_PATH = (
    BASE_DIR / "notebooks" / "models" / "no_show_threshold.pkl"
)
FORECASTING_MODEL_PATH = (
    BASE_DIR / "models" / "demand_forecasting_model.pkl"
)
FORECASTING_FEATURES_PATH = (
    BASE_DIR / "models" / "forecasting_feature_columns.pkl"
)
FORECASTING_COMPARISON_PATH = (
    BASE_DIR / "models" / "forecasting_model_comparison.csv"
)

# These are the original input fields used to train the classification model.
CATEGORICAL_INPUTS = [
    "specialty",
    "gender",
    "disability",
    "place",
    "appointment_shift",
    "rain_intensity",
    "heat_intensity",
]

NUMERICAL_INPUTS = [
    "appointment_time",
    "age",
    "under_12_years_old",
    "over_60_years_old",
    "patient_needs_companion",
    "average_temp_day",
    "average_rain_day",
    "max_temp_day",
    "max_rain_day",
    "rainy_day_before",
    "storm_day_before",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "Scholarship",
    "SMS_received",
]

BINARY_INPUTS = {
    "under_12_years_old",
    "over_60_years_old",
    "patient_needs_companion",
    "rainy_day_before",
    "storm_day_before",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "Scholarship",
    "SMS_received",
}


# ---------------------------------------------------------------------
# 2. LOAD DATA AND TRAINED ARTIFACTS
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_dataset(path_string):
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path)
    required = set(CATEGORICAL_INPUTS + NUMERICAL_INPUTS + [
        "no_show", "appointment_date_continuous"
    ])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )
    return data


@st.cache_resource(show_spinner=False)
def load_classification_artifacts():
    required_paths = [
        CLASSIFICATION_MODEL_PATH,
        CLASSIFICATION_PREPROCESSOR_PATH,
        THRESHOLD_PATH,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required classification file not found: {path}")

    model = joblib.load(CLASSIFICATION_MODEL_PATH)
    preprocessor = joblib.load(CLASSIFICATION_PREPROCESSOR_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))

    if not 0 < threshold < 1:
        raise ValueError("The saved classification threshold must be between 0 and 1.")

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "The saved preprocessing pipeline does not contain feature_names_in_. "
            "Please check that the correct trained preprocessor is in notebooks/models."
        )

    expected_features = list(preprocessor.feature_names_in_)
    return model, preprocessor, threshold, expected_features


@st.cache_resource(show_spinner=False)
def load_forecasting_artifacts():
    for path in [FORECASTING_MODEL_PATH, FORECASTING_FEATURES_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required forecasting file not found: {path}")

    model = joblib.load(FORECASTING_MODEL_PATH)
    feature_columns = list(joblib.load(FORECASTING_FEATURES_PATH))
    return model, feature_columns


# ---------------------------------------------------------------------
# 3. SHARED HELPERS
# ---------------------------------------------------------------------

def show_missing_files(paths):
    missing = [str(path.relative_to(BASE_DIR)) for path in paths if not path.exists()]
    if missing:
        st.error("Some required project files are missing:")
        for item in missing:
            st.write(f"- `{item}`")
        st.info(
            "Keep the original project folder structure. Do not move the model "
            "files out of their folders."
        )
        return True
    return False


def safe_numeric_default(series, fallback=0.0):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float(fallback)
    return float(values.median())


def make_classification_input(raw_values, appointment_date, expected_features):
    """Build the exact 40-column input expected by the saved preprocessor."""
    row = dict(raw_values)

    date_value = pd.Timestamp(appointment_date)
    row["appointment_year"] = int(date_value.year)
    row["appointment_month"] = int(date_value.month)
    row["appointment_day"] = int(date_value.day)
    row["appointment_dayofweek"] = int(date_value.dayofweek)
    row["appointment_is_weekend"] = int(date_value.dayofweek >= 5)

    # Missingness indicators are zero because the app collects a value
    # for every field. Unknown categories are handled by the fitted encoder.
    for feature in [
        "specialty",
        "disability",
        "place",
        "age",
        "average_temp_day",
        "average_rain_day",
        "max_temp_day",
        "max_rain_day",
    ]:
        row[f"{feature}_was_missing"] = 0

    # Keep category labels and interval boundaries identical to notebook
    # 02_Data_Preprocessing.ipynb (age_bins with right=False; time cutoff 16).
    age = float(row["age"])
    if 0 <= age < 12:
        row["age_group"] = "Child"
    elif 12 <= age < 18:
        row["age_group"] = "Teenager"
    elif 18 <= age < 35:
        row["age_group"] = "Young Adult"
    elif 35 <= age < 60:
        row["age_group"] = "Adult"
    elif 60 <= age < 120:
        row["age_group"] = "Senior"
    else:
        # pd.cut(..., bins=[0, 12, 18, 35, 60, 120], right=False)
        # produces a missing category outside the defined intervals.
        row["age_group"] = "Unknown"

    appointment_hour = pd.to_numeric(
        pd.Series([row["appointment_time"]]), errors="coerce"
    ).iloc[0]
    if pd.isna(appointment_hour):
        row["appointment_hour"] = np.nan
        row["appointment_period"] = "Unknown"
    else:
        row["appointment_hour"] = float(appointment_hour)
        if appointment_hour < 12:
            row["appointment_period"] = "Morning"
        elif appointment_hour < 16:
            row["appointment_period"] = "Afternoon"
        else:
            row["appointment_period"] = "Evening"

    missing_expected = [feature for feature in expected_features if feature not in row]
    if missing_expected:
        raise ValueError(
            "The app could not create these trained model inputs: "
            + ", ".join(missing_expected)
        )

    # The saved preprocessor was trained on this exact column order.
    input_frame = pd.DataFrame(
        [[row[feature] for feature in expected_features]],
        columns=expected_features,
    )
    return input_frame


def build_forecast_features(history, forecast_date, feature_columns):
    """Create the same calendar, lag and rolling features used during training."""
    date_value = pd.Timestamp(forecast_date)
    values = {
        "year": date_value.year,
        "month": date_value.month,
        "day": date_value.day,
        "day_of_week_num": date_value.dayofweek,
        "is_weekend": int(date_value.dayofweek in [5, 6]),
        "lag_1": float(history.iloc[-1]),
        "lag_7": float(history.iloc[-7]),
        "lag_14": float(history.iloc[-14]),
        "rolling_mean_7": float(history.iloc[-7:].mean()),
        "rolling_mean_14": float(history.iloc[-14:].mean()),
    }
    missing = [column for column in feature_columns if column not in values]
    if missing:
        raise ValueError(
            "The forecasting feature file contains unsupported fields: "
            + ", ".join(missing)
        )
    return pd.DataFrame([[values[column] for column in feature_columns]],
                         columns=feature_columns)


# ---------------------------------------------------------------------
# 4. APPLICATION HEADER AND NAVIGATION
# ---------------------------------------------------------------------

st.title("🏥 Medical Appointment No-Show Prediction & Demand Forecasting")
st.caption(
    "GUVI / HCL | Healthcare Operations & Resource Management"
)
st.write(
    "This application contains two modules: patient no-show risk prediction "
    "and daily appointment demand forecasting."
)

selected_page = st.sidebar.radio(
    "Select a module",
    ["Project Overview", "No-Show Prediction", "Demand Forecasting"],
)

try:
    data = load_dataset(str(DATA_PATH))
except Exception as error:
    st.error(f"Unable to load the project dataset: {error}")
    st.stop()


# ---------------------------------------------------------------------
# 5. PROJECT OVERVIEW
# ---------------------------------------------------------------------

if selected_page == "Project Overview":
    st.header("Project Overview")

    total_appointments = len(data)
    no_show_count = int(
        data["no_show"].astype(str).str.strip().str.lower().eq("yes").sum()
    )
    show_count = total_appointments - no_show_count
    no_show_rate = (
        no_show_count / total_appointments * 100 if total_appointments else 0
    )

    date_series = pd.to_datetime(
        data["appointment_date_continuous"], errors="coerce"
    ).dropna()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total appointments", f"{total_appointments:,}")
    c2.metric("Attended", f"{show_count:,}")
    c3.metric("No-shows", f"{no_show_count:,}")
    c4.metric("No-show rate", f"{no_show_rate:.2f}%")

    if not date_series.empty:
        st.write(
            f"**Dataset date range:** {date_series.min().date()} "
            f"to {date_series.max().date()}"
        )

    st.subheader("Available modules")
    left, right = st.columns(2)
    with left:
        st.markdown("### 1. No-Show Prediction")
        st.write(
            "Enter patient, appointment, health and environmental details "
            "to estimate the probability of missing an appointment."
        )
    with right:
        st.markdown("### 2. Demand Forecasting")
        st.write(
            "Use historical daily appointment volumes to forecast upcoming "
            "overall demand."
        )

    st.subheader("Project data")
    st.write(f"Rows: **{data.shape[0]:,}** | Columns: **{data.shape[1]}**")
    st.dataframe(data.head(10), use_container_width=True)

    st.info(
        "The supplied forecasting model was trained on overall daily appointment "
        "counts. It does not contain specialty-specific forecasting inputs."
    )


# ---------------------------------------------------------------------
# 6. NO-SHOW CLASSIFICATION MODULE
# ---------------------------------------------------------------------

elif selected_page == "No-Show Prediction":
    st.header("Patient No-Show Risk Prediction")
    st.write(
        "Complete the form and click **Predict No-Show**. "
        "The model returns the estimated no-show probability."
    )

    classification_paths = [
        CLASSIFICATION_MODEL_PATH,
        CLASSIFICATION_PREPROCESSOR_PATH,
        THRESHOLD_PATH,
    ]
    if show_missing_files(classification_paths):
        st.stop()

    try:
        with st.spinner("Loading the trained classification model..."):
            model, preprocessor, threshold, expected_features = (
                load_classification_artifacts()
            )
    except Exception as error:
        st.error(f"Could not load the classification model: {error}")
        st.stop()

    # Check the loaded model and preprocessor against the supplied dataset.
    required_raw = CATEGORICAL_INPUTS + NUMERICAL_INPUTS
    absent_raw = [column for column in required_raw if column not in data.columns]
    if absent_raw:
        st.error("Dataset does not contain: " + ", ".join(absent_raw))
        st.stop()

    st.success(
        f"Classification model loaded | "
        f"{len(expected_features)} trained input features | "
        f"Decision threshold: {threshold:.2f}"
    )

    with st.form("no_show_form"):
        st.subheader("Patient and appointment information")
        raw_values = {}

        st.markdown("**Categorical information**")
        cat_columns = st.columns(2)
        for index, feature in enumerate(CATEGORICAL_INPUTS):
            options = (
                data[feature]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
                .tolist()
            )
            options = sorted(value for value in options if value)
            if "Unknown" not in options:
                options.append("Unknown")
            if not options:
                options = ["Unknown"]

            with cat_columns[index % 2]:
                default_index = 0
                raw_values[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options,
                    index=default_index,
                    key=f"noshow_{feature}",
                )

        st.markdown("**Numerical and health information**")
        num_columns = st.columns(2)

        for index, feature in enumerate(NUMERICAL_INPUTS):
            series = pd.to_numeric(data[feature], errors="coerce")
            default_value = safe_numeric_default(series)

            if feature in BINARY_INPUTS:
                with num_columns[index % 2]:
                    raw_values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        [0, 1],
                        index=int(default_value >= 0.5),
                        format_func=lambda value: "Yes" if value == 1 else "No",
                        key=f"noshow_{feature}",
                    )
            else:
                minimum = float(series.min()) if series.notna().any() else 0.0
                maximum = float(series.max()) if series.notna().any() else 100.0
                if minimum == maximum:
                    maximum = minimum + 1.0
                default_value = min(max(default_value, minimum), maximum)

                with num_columns[index % 2]:
                    raw_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=float(minimum),
                        max_value=float(maximum),
                        value=float(default_value),
                        key=f"noshow_{feature}",
                    )

        valid_dates = pd.to_datetime(
            data["appointment_date_continuous"], errors="coerce"
        ).dropna()
        if valid_dates.empty:
            st.error("The dataset does not contain valid appointment dates.")
            st.stop()

        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()
        today = pd.Timestamp.today().date()
        # Historical training data ends in the past; permit future appointment
        # dates while keeping the picker anchored to the available date range.
        default_date = max(max_date, today)

        appointment_date = st.date_input(
            "Appointment date",
            value=default_date,
            min_value=min_date,
        )

        submitted = st.form_submit_button(
            "Predict No-Show",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            with st.spinner("Calculating no-show risk..."):
                input_frame = make_classification_input(
                    raw_values, appointment_date, expected_features
                )
                transformed = preprocessor.transform(input_frame)

                if not hasattr(model, "predict_proba"):
                    raise ValueError(
                        "The saved classification model does not support probability output."
                    )

                classes = list(model.classes_)
                if "yes" not in classes:
                    raise ValueError(
                        "The saved model does not contain the expected 'yes' class."
                    )

                yes_index = classes.index("yes")
                probability = float(
                    model.predict_proba(transformed)[0][yes_index]
                )
                probability = min(max(probability, 0.0), 1.0)
                predicted_no_show = probability >= threshold

            st.divider()
            st.subheader("Prediction result")

            metric_col, result_col = st.columns([1, 2])
            with metric_col:
                st.metric("No-show probability", f"{probability * 100:.2f}%")
            with result_col:
                if predicted_no_show:
                    st.error(
                        "Higher no-show risk: the model predicts that the "
                        "patient may miss the appointment."
                    )
                else:
                    st.success(
                        "Lower no-show risk: the model predicts that the "
                        "patient is more likely to attend."
                    )

            st.progress(int(round(probability * 100)))
            st.caption(
                f"Saved decision threshold: {threshold:.2f}. "
                "This is a model estimate, not a clinical or personal certainty."
            )

            result_table = pd.DataFrame({
                "Measure": [
                    "Estimated no-show probability",
                    "Estimated attendance probability",
                    "Decision threshold",
                    "Model decision",
                ],
                "Value": [
                    f"{probability * 100:.2f}%",
                    f"{(1 - probability) * 100:.2f}%",
                    f"{threshold:.2f}",
                    "No-show risk" if predicted_no_show else "Likely to attend",
                ],
            })
            st.dataframe(result_table, hide_index=True, use_container_width=True)

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")
            st.write(
                "Please check that the model files in `notebooks/models/` "
                "belong to this project ZIP and have not been replaced by "
                "models trained with different columns."
            )


# ---------------------------------------------------------------------
# 7. DAILY DEMAND FORECASTING MODULE
# ---------------------------------------------------------------------

elif selected_page == "Demand Forecasting":
    st.header("Daily Appointment Demand Forecasting")
    st.write(
        "This module forecasts overall daily appointment volume using the "
        "saved Random Forest regression model and historical appointment counts."
    )

    forecasting_paths = [
        FORECASTING_MODEL_PATH,
        FORECASTING_FEATURES_PATH,
    ]
    if show_missing_files(forecasting_paths):
        st.stop()

    try:
        with st.spinner("Loading the trained demand forecasting model..."):
            forecast_model, forecast_features = load_forecasting_artifacts()
    except Exception as error:
        st.error(f"Could not load the forecasting model: {error}")
        st.stop()

    # Match notebook 03: retain every valid dated source appointment row.
    # Exact duplicate feature rows are not removed because the dataset has no
    # unique appointment ID to prove they are duplicate appointments.
    forecast_source = data.copy()
    forecast_source["appointment_date_continuous"] = pd.to_datetime(
        forecast_source["appointment_date_continuous"], errors="coerce"
    )
    forecast_source = forecast_source.dropna(
        subset=["appointment_date_continuous"]
    )

    daily_counts = (
        forecast_source.groupby("appointment_date_continuous")
        .size()
        .sort_index()
        .astype(float)
    )

    # Ensure the historical series has a continuous daily calendar.
    if not daily_counts.empty:
        full_calendar = pd.date_range(
            daily_counts.index.min(), daily_counts.index.max(), freq="D"
        )
        daily_counts = daily_counts.reindex(full_calendar, fill_value=0.0)

    if len(daily_counts) < 14:
        st.error(
            "At least 14 days of historical appointment counts are required "
            "to calculate the trained lag and rolling-average features."
        )
        st.stop()

    st.success(
        "Demand forecasting model loaded | "
        f"{len(forecast_features)} trained features"
    )

    latest_date = daily_counts.index.max()
    first_date = daily_counts.index.min()

    k1, k2, k3 = st.columns(3)
    k1.metric("Historical days", f"{len(daily_counts):,}")
    k2.metric("Average daily appointments", f"{daily_counts.mean():,.1f}")
    k3.metric("Latest recorded daily volume", f"{daily_counts.iloc[-1]:,.0f}")

    st.write(
        f"**Historical period:** {first_date.date()} to {latest_date.date()}"
    )

    # The supplied source data has a severe volume discontinuity beginning
    # 2021-04-03. Surface this limitation in the UI so low forecasts are not
    # mistaken for normal clinic demand or a proven operational trend.
    known_change_date = pd.Timestamp("2021-04-03")
    if first_date <= pd.Timestamp("2021-03-01") and latest_date >= known_change_date:
        earlier_period = daily_counts.loc["2021-03-01":"2021-04-02"]
        later_period = daily_counts.loc["2021-04-03":]
        if not earlier_period.empty and not later_period.empty:
            earlier_mean = float(earlier_period.mean())
            later_mean = float(later_period.mean())
            st.warning(
                "Source-data quality warning: daily appointments fall sharply "
                "from 1,512 on 2021-04-02 to 1 on 2021-04-03. The mean is "
                f"{earlier_mean:.2f} appointments/day before the change and "
                f"{later_mean:.2f} afterward. Confirm whether this is a real "
                "operational change or incomplete data extraction before using "
                "these forecasts for staffing decisions."
            )
            st.info(
                "The forecast starts from the latest observed low-volume period. "
                "It therefore reflects the recent source data, not the earlier "
                "historical average of the full dataset."
            )

    st.subheader("Historical daily appointment volume")
    historical_frame = daily_counts.rename("Appointments").reset_index()
    historical_frame.columns = ["Appointment date", "Appointments"]
    st.line_chart(
        historical_frame.set_index("Appointment date")["Appointments"],
        use_container_width=True,
    )

    st.subheader("Generate future demand forecast")
    horizon = st.selectbox(
        "Forecast period",
        [7, 14, 30],
        index=0,
        format_func=lambda days: f"Next {days} days",
    )

    if st.button("Generate Forecast", type="primary", use_container_width=True):
        try:
            with st.spinner("Generating daily demand forecasts..."):
                history = daily_counts.astype(float).copy()
                forecast_rows = []

                for step in range(1, int(horizon) + 1):
                    next_date = latest_date + pd.Timedelta(days=step)

                    if len(history) < 14:
                        raise ValueError(
                            "Insufficient historical observations for lag features."
                        )

                    feature_frame = build_forecast_features(
                        history, next_date, forecast_features
                    )
                    prediction = float(forecast_model.predict(feature_frame)[0])
                    prediction = max(0.0, prediction)

                    forecast_rows.append({
                        "Appointment date": next_date,
                        "Predicted appointments": prediction,
                    })

                    # Recursive forecasting: each predicted day becomes history
                    # for the next day's lag and rolling-average features.
                    history.loc[next_date] = prediction

            forecast_frame = pd.DataFrame(forecast_rows)
            total_forecast = forecast_frame["Predicted appointments"].sum()
            average_forecast = forecast_frame["Predicted appointments"].mean()
            peak_row = forecast_frame.loc[
                forecast_frame["Predicted appointments"].idxmax()
            ]

            st.divider()
            st.subheader("Forecast results")

            f1, f2, f3 = st.columns(3)
            f1.metric("Total predicted appointments", f"{total_forecast:,.0f}")
            f2.metric("Average per day", f"{average_forecast:,.1f}")
            f3.metric(
                "Highest predicted day",
                f"{peak_row['Predicted appointments']:,.0f}",
            )

            chart_frame = forecast_frame.set_index("Appointment date")
            st.line_chart(
                chart_frame["Predicted appointments"],
                use_container_width=True,
            )

            display_frame = forecast_frame.copy()
            display_frame["Predicted appointments"] = (
                display_frame["Predicted appointments"].round(0).astype(int)
            )
            st.dataframe(
                display_frame,
                hide_index=True,
                use_container_width=True,
            )

            csv_data = display_frame.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download forecast CSV",
                data=csv_data,
                file_name="medical_appointment_demand_forecast.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.caption(
                "Forecasts are recursive model estimates based on historical overall "
                "daily counts. Forecast uncertainty is not represented."
            )

        except Exception as error:
            st.error(f"Forecast could not be generated: {error}")

    # Show the model comparison saved by the forecasting notebook, when available.
    if FORECASTING_COMPARISON_PATH.exists():
        with st.expander("View saved forecasting model comparison"):
            try:
                comparison = pd.read_csv(FORECASTING_COMPARISON_PATH)
                st.dataframe(comparison, hide_index=True, use_container_width=True)
            except Exception as error:
                st.warning(f"Could not read model comparison file: {error}")


# ---------------------------------------------------------------------
# 8. FOOTER
# ---------------------------------------------------------------------

st.divider()
st.caption(
    "GUVI / HCL Medical Appointment No-Show Prediction & Demand Forecasting "
    "| Streamlit application"
)
