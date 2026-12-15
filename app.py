from datetime import date, timedelta

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "models/aussie_rain_tree.joblib"

st.set_page_config(page_title="Will it rain tomorrow? 🌦️", page_icon="🌦️", layout="wide")


# ---------------------------------------------------------------------------
# Load the model and everything needed to use it
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts(path: str) -> dict:
    """Load a dict with the model, imputer, scaler, encoder and column lists."""
    return joblib.load(path)


aussie_rain = load_artifacts(MODEL_PATH)
model = aussie_rain["model"]
imputer = aussie_rain["imputer"]
scaler = aussie_rain["scaler"]
encoder = aussie_rain["encoder"]
input_cols = aussie_rain["input_cols"]
numeric_cols = aussie_rain["numeric_cols"]
categorical_cols = aussie_rain["categorical_cols"]
encoded_cols = aussie_rain["encoded_cols"]


# ---------------------------------------------------------------------------
# Preprocessing and prediction
# ---------------------------------------------------------------------------
def preprocess(input_df: pd.DataFrame) -> pd.DataFrame:
    """Impute -> scale -> one-hot encode."""
    df = input_df.copy()
    # 1. Fill missing numbers with the mean from the training data
    df[numeric_cols] = imputer.transform(df[numeric_cols])
    # 2. Scale numbers to the range [0, 1] (MinMaxScaler)
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    # 3. One-hot encode categories (a missing value is its own category, nan).
    #    Cast to object so a column with only NaN does not become a float column.
    df[categorical_cols] = df[categorical_cols].astype(object)
    df[encoded_cols] = encoder.transform(df[categorical_cols])
    return df[numeric_cols + encoded_cols]


def predict(input_df: pd.DataFrame):
    X = preprocess(input_df)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    proba_yes = proba[list(model.classes_).index("Yes")]
    return pred, proba_yes, X


# ---------------------------------------------------------------------------
# Labels and default values for the interface
# ---------------------------------------------------------------------------
FEATURE_INFO = {
    # column: (label, unit, step)
    "MinTemp": ("Lowest temperature", "°C", 0.1),
    "MaxTemp": ("Highest temperature", "°C", 0.1),
    "Temp9am": ("Temperature at 9 am", "°C", 0.1),
    "Temp3pm": ("Temperature at 3 pm", "°C", 0.1),
    "Rainfall": ("Rain today", "mm", 0.1),
    "Evaporation": ("Evaporation", "mm", 0.1),
    "Sunshine": ("Hours of sunshine", "hours", 0.1),
    "Cloud9am": ("Cloud cover at 9 am", "0–9", 1.0),
    "Cloud3pm": ("Cloud cover at 3 pm", "0–9", 1.0),
    "WindGustSpeed": ("Strongest wind gust", "km/h", 1.0),
    "WindSpeed9am": ("Wind speed at 9 am", "km/h", 1.0),
    "WindSpeed3pm": ("Wind speed at 3 pm", "km/h", 1.0),
    "Humidity9am": ("Humidity at 9 am", "%", 1.0),
    "Humidity3pm": ("Humidity at 3 pm", "%", 1.0),
    "Pressure9am": ("Air pressure at 9 am", "hPa", 0.1),
    "Pressure3pm": ("Air pressure at 3 pm", "hPa", 0.1),
}

# Input limits come from the data the scaler was trained on
LIMITS = {
    col: (float(lo), float(hi))
    for col, lo, hi in zip(scaler.feature_names_in_, scaler.data_min_, scaler.data_max_)
}
MEANS = {col: float(v) for col, v in zip(imputer.feature_names_in_, imputer.statistics_)}

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
UNKNOWN = "Unknown"
LOCATIONS = [c for c in encoder.categories_[0] if isinstance(c, str)]

PRESETS = {
    "Normal day (average values)": {
        **{col: round(MEANS[col], 1) for col in numeric_cols},
        "WindGustDir": "W", "WindDir9am": "N", "WindDir3pm": "SE", "RainToday": "No",
    },
    "Dry sunny day": {
        "MinTemp": 15.0, "MaxTemp": 31.0, "Temp9am": 21.0, "Temp3pm": 30.0,
        "Rainfall": 0.0, "Evaporation": 8.0, "Sunshine": 11.5,
        "Cloud9am": 1.0, "Cloud3pm": 1.0,
        "WindGustSpeed": 35.0, "WindSpeed9am": 11.0, "WindSpeed3pm": 17.0,
        "Humidity9am": 45.0, "Humidity3pm": 22.0,
        "Pressure9am": 1019.0, "Pressure3pm": 1015.5,
        "WindGustDir": "NE", "WindDir9am": "NE", "WindDir3pm": "E", "RainToday": "No",
    },
    "Cloudy wet day": {
        "MinTemp": 12.0, "MaxTemp": 16.5, "Temp9am": 13.5, "Temp3pm": 15.0,
        "Rainfall": 12.0, "Evaporation": 1.5, "Sunshine": 0.5,
        "Cloud9am": 8.0, "Cloud3pm": 8.0,
        "WindGustSpeed": 61.0, "WindSpeed9am": 22.0, "WindSpeed3pm": 30.0,
        "Humidity9am": 95.0, "Humidity3pm": 88.0,
        "Pressure9am": 1006.0, "Pressure3pm": 1004.0,
        "WindGustDir": "NW", "WindDir9am": "NW", "WindDir3pm": "WNW", "RainToday": "Yes",
    },
}


def apply_preset():
    for key, value in PRESETS[st.session_state["preset"]].items():
        st.session_state[key] = value


# Starting values for the inputs
if "initialized" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()
    st.session_state["Location"] = "Sydney"
    st.session_state["initialized"] = True


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .result-card {border-radius: 16px; padding: 28px 32px; color: #fff; margin-bottom: 12px;}
    .result-card h2 {margin: 0 0 6px 0; color: #fff;}
    .result-card p {margin: 0 0 4px 0; font-size: 1.05rem; opacity: .92;}
    .rain {background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);}
    .dry  {background: linear-gradient(135deg, #f7971e 0%, #ffd200 100%); color: #3b2a00;}
    .dry h2, .dry p {color: #3b2a00;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌦️ Will it rain tomorrow in Australia?")
st.markdown(
    "Enter today's weather at a weather station, and the app tells you if it will rain "
    "tomorrow (**RainTomorrow**). It uses a **Random Forest** model (200 trees) trained on "
    "`weatherAUS.csv`: about 10 years of daily weather from 49 stations in Australia."
)

# --- Sidebar: presets and missing values -----------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    st.selectbox(
        "Fill in example values",
        list(PRESETS),
        key="preset",
        on_change=apply_preset,
        help="Fills all fields with example values. You can change them after.",
    )
    st.divider()
    st.subheader("🕳️ Missing data")
    missing = st.multiselect(
        "Which values do you not have?",
        options=numeric_cols,
        format_func=lambda c: FEATURE_INFO[c][0],
        help="These values go to the model as empty (NaN). The SimpleImputer fills them "
             "with the average from the training data.",
    )
    st.caption(
        "For wind direction and \"Did it rain today?\" you can choose \"Unknown\". "
        "The OneHotEncoder has a separate category for missing values."
    )


def num_input(col: str):
    label, unit, step = FEATURE_INFO[col]
    lo, hi = LIMITS[col]
    is_missing = col in missing
    st.number_input(
        f"{label}, {unit}",
        min_value=lo,
        max_value=hi,
        step=step,
        key=col,
        disabled=is_missing,
        help=f"Range in the training data: {lo:g} to {hi:g}. Average: {MEANS[col]:.1f}",
    )


def dir_input(col: str, label: str):
    st.selectbox(label, COMPASS + [UNKNOWN], key=col)


left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("📍 Weather station")
    c_loc, c_date = st.columns(2)
    with c_loc:
        st.selectbox("Location", LOCATIONS, key="Location")
    with c_date:
        st.date_input("Date of the weather data", value=date.today(), key="obs_date",
                      format="DD.MM.YYYY")

    tab_temp, tab_wind, tab_hum, tab_sun = st.tabs(
        ["🌡️ Temperature", "💨 Wind", "💧 Humidity and pressure", "☀️ Sun, clouds, rain"]
    )
    with tab_temp:
        c1, c2 = st.columns(2)
        with c1:
            num_input("MinTemp")
            num_input("Temp9am")
        with c2:
            num_input("MaxTemp")
            num_input("Temp3pm")
    with tab_wind:
        c1, c2 = st.columns(2)
        with c1:
            num_input("WindGustSpeed")
            num_input("WindSpeed9am")
            num_input("WindSpeed3pm")
        with c2:
            dir_input("WindGustDir", "Direction of strongest gust")
            dir_input("WindDir9am", "Wind direction at 9 am")
            dir_input("WindDir3pm", "Wind direction at 3 pm")
    with tab_hum:
        c1, c2 = st.columns(2)
        with c1:
            num_input("Humidity9am")
            num_input("Pressure9am")
        with c2:
            num_input("Humidity3pm")
            num_input("Pressure3pm")
    with tab_sun:
        c1, c2 = st.columns(2)
        with c1:
            num_input("Sunshine")
            num_input("Cloud9am")
            num_input("Cloud3pm")
        with c2:
            num_input("Rainfall")
            num_input("Evaporation")
            st.radio(
                "Did it rain today?", ["No", "Yes", UNKNOWN], key="RainToday",
                horizontal=True,
            )


def collect_input() -> pd.DataFrame:
    row = {}
    for col in input_cols:
        value = st.session_state[col]
        if col in numeric_cols:
            row[col] = np.nan if col in missing else float(value)
        else:
            row[col] = np.nan if value == UNKNOWN else value
    return pd.DataFrame([row], columns=input_cols)


with right:
    st.subheader("🔮 Forecast")
    clicked = st.button("Predict tomorrow's weather", type="primary", width="stretch")

    if clicked:
        input_df = collect_input()
        pred, proba_yes, X = predict(input_df)
        forecast_date = st.session_state["obs_date"] + timedelta(days=1)
        st.session_state["last_result"] = (input_df, pred, proba_yes, X, forecast_date)

    if "last_result" in st.session_state:
        input_df, pred, proba_yes, X, forecast_date = st.session_state["last_result"]
        date_text = forecast_date.strftime("%A, %d %B %Y")
        location = input_df.loc[0, "Location"]
        if pred == "Yes":
            st.markdown(
                f"""<div class="result-card rain"><h2>🌧️ Rain is expected</h2>
                <p>📅 {date_text} · 📍 {location}</p>
                <p>RainTomorrow = <b>Yes</b> · chance of rain <b>{proba_yes:.1%}</b></p></div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="result-card dry"><h2>☀️ No rain expected</h2>
                <p>📅 {date_text} · 📍 {location}</p>
                <p>RainTomorrow = <b>No</b> · chance of no rain <b>{1 - proba_yes:.1%}</b></p></div>""",
                unsafe_allow_html=True,
            )

        m1, m2 = st.columns(2)
        m1.metric("Chance of rain", f"{proba_yes:.1%}")
        m2.metric("Chance of no rain", f"{1 - proba_yes:.1%}")
        st.progress(float(proba_yes), text="Chance of rain")
        st.caption(
            "The chance is the average of the rain probabilities from all 200 trees. "
            "The model says \"Yes\" when the chance is above 50%."
        )

        with st.expander("🔍 How the data was prepared"):
            st.markdown("**1. Your input** (NaN means missing)")
            st.dataframe(input_df.T.rename(columns={0: "value"}).astype(str), width="stretch")
            st.markdown(
                "**2. After filling missing values and MinMax scaling**: numbers are now between 0 and 1"
            )
            st.dataframe(X[numeric_cols].T.rename(columns={0: "value"}), width="stretch")
            st.markdown("**3. After one-hot encoding**: the categories set to 1")
            active = X[encoded_cols].iloc[0]
            st.write(", ".join(f"`{c}`" for c in active[active == 1].index))
            st.caption(f"In total, the model gets {X.shape[1]} features.")
    else:
        st.info("Fill in the data on the left and press the button to get a forecast.")

st.divider()
with st.expander("Which features matter most to the model", expanded=True):
    importances = (
        pd.Series(model.feature_importances_, index=model.feature_names_in_)
        .sort_values(ascending=False)
        .head(12)
        .rename_axis("feature")
        .reset_index(name="importance")
    )
    chart = (
        alt.Chart(importances)
        .mark_bar(color="#2a5298")
        .encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
        )
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Random Forest feature importance (Gini), top 12 features.")
