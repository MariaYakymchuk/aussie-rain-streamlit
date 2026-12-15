import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "models/aussie_rain_tree.joblib"

st.set_page_config(page_title="Чи буде завтра дощ? 🌦️", page_icon="🌦️", layout="wide")


# ---------------------------------------------------------------------------
# Завантаження моделі та всіх компонент для інференсу
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts(path: str) -> dict:
    """Завантажує словник з моделлю, імпʼютером, скейлером, енкодером і списками колонок."""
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
# Препроцесинг і прогноз (той самий порядок кроків, що й на лекції)
# ---------------------------------------------------------------------------
def preprocess(input_df: pd.DataFrame) -> pd.DataFrame:
    """Імпутація -> масштабування -> one-hot кодування."""
    df = input_df.copy()
    # 1. Імпутація пропущених числових значень (середні з тренувального набору)
    df[numeric_cols] = imputer.transform(df[numeric_cols])
    # 2. Масштабування числових ознак у діапазон [0, 1] (MinMaxScaler)
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    # 3. One-hot кодування категоріальних ознак (пропуск -> окрема категорія nan).
    #    Приводимо до object, щоб колонка лише з NaN не стала float-колонкою.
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
# Довідкові значення для інтерфейсу
# ---------------------------------------------------------------------------
FEATURE_INFO = {
    # колонка: (підпис, одиниці, крок)
    "MinTemp": ("Мінімальна температура", "°C", 0.1),
    "MaxTemp": ("Максимальна температура", "°C", 0.1),
    "Temp9am": ("Температура о 9:00", "°C", 0.1),
    "Temp3pm": ("Температура о 15:00", "°C", 0.1),
    "Rainfall": ("Кількість опадів за сьогодні", "мм", 0.1),
    "Evaporation": ("Випаровування", "мм", 0.1),
    "Sunshine": ("Сонячне сяйво", "год", 0.1),
    "Cloud9am": ("Хмарність о 9:00", "окти, 0–9", 1.0),
    "Cloud3pm": ("Хмарність о 15:00", "окти, 0–9", 1.0),
    "WindGustSpeed": ("Швидкість найсильнішого пориву", "км/год", 1.0),
    "WindSpeed9am": ("Швидкість вітру о 9:00", "км/год", 1.0),
    "WindSpeed3pm": ("Швидкість вітру о 15:00", "км/год", 1.0),
    "Humidity9am": ("Вологість о 9:00", "%", 1.0),
    "Humidity3pm": ("Вологість о 15:00", "%", 1.0),
    "Pressure9am": ("Тиск о 9:00", "гПа", 0.1),
    "Pressure3pm": ("Тиск о 15:00", "гПа", 0.1),
}

# Межі введення беремо з даних, на яких навчався скейлер
LIMITS = {
    col: (float(lo), float(hi))
    for col, lo, hi in zip(scaler.feature_names_in_, scaler.data_min_, scaler.data_max_)
}
MEANS = {col: float(v) for col, v in zip(imputer.feature_names_in_, imputer.statistics_)}

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
UNKNOWN = "Невідомо"
LOCATIONS = [c for c in encoder.categories_[0] if isinstance(c, str)]

PRESETS = {
    "Типовий день (середні значення)": {
        **{col: round(MEANS[col], 1) for col in numeric_cols},
        "WindGustDir": "W", "WindDir9am": "N", "WindDir3pm": "SE", "RainToday": "No",
    },
    "Сухий сонячний день": {
        "MinTemp": 15.0, "MaxTemp": 31.0, "Temp9am": 21.0, "Temp3pm": 30.0,
        "Rainfall": 0.0, "Evaporation": 8.0, "Sunshine": 11.5,
        "Cloud9am": 1.0, "Cloud3pm": 1.0,
        "WindGustSpeed": 35.0, "WindSpeed9am": 11.0, "WindSpeed3pm": 17.0,
        "Humidity9am": 45.0, "Humidity3pm": 22.0,
        "Pressure9am": 1019.0, "Pressure3pm": 1015.5,
        "WindGustDir": "NE", "WindDir9am": "NE", "WindDir3pm": "E", "RainToday": "No",
    },
    "Похмурий вологий день": {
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


# Стартові значення віджетів
if "initialized" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()
    st.session_state["Location"] = "Sydney"
    st.session_state["initialized"] = True


# ---------------------------------------------------------------------------
# Інтерфейс
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .result-card {border-radius: 16px; padding: 28px 32px; color: #fff; margin-bottom: 12px;}
    .result-card h2 {margin: 0 0 6px 0; color: #fff;}
    .result-card p {margin: 0; font-size: 1.05rem; opacity: .92;}
    .rain {background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);}
    .dry  {background: linear-gradient(135deg, #f7971e 0%, #ffd200 100%); color: #3b2a00;}
    .dry h2, .dry p {color: #3b2a00;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌦️ Чи піде завтра дощ в Австралії?")
st.markdown(
    "Застосунок прогнозує, чи буде завтра дощ (**RainTomorrow**), за сьогоднішніми "
    "спостереженнями метеостанції. Модель **Random Forest** (200 дерев) навчена на "
    "датасеті `weatherAUS.csv`: близько 10 років щоденних спостережень з 49 австралійських станцій."
)

# --- Бічна панель: шаблони та пропущені значення ---------------------------
with st.sidebar:
    st.header("⚙️ Налаштування")
    st.selectbox(
        "Заповнити поля шаблоном",
        list(PRESETS),
        key="preset",
        on_change=apply_preset,
        help="Підставляє готовий набір значень, які далі можна редагувати.",
    )
    st.divider()
    st.subheader("🕳️ Відсутні вимірювання")
    missing = st.multiselect(
        "Для яких ознак немає даних?",
        options=numeric_cols,
        format_func=lambda c: FEATURE_INFO[c][0],
        help="Ці ознаки надійдуть у модель як пропуски (NaN), і SimpleImputer "
             "замінить їх середнім значенням з тренувального набору, як на лекції.",
    )
    st.caption(
        "Для напрямку вітру та «Дощ сьогодні» можна обрати варіант «Невідомо»: "
        "OneHotEncoder має для пропуску окрему категорію."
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
        help=f"Діапазон у тренувальних даних: {lo:g} … {hi:g}. Середнє: {MEANS[col]:.1f}",
    )


def dir_input(col: str, label: str):
    st.selectbox(label, COMPASS + [UNKNOWN], key=col)


left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("📍 Метеостанція")
    st.selectbox("Локація", LOCATIONS, key="Location")

    tab_temp, tab_wind, tab_hum, tab_sun = st.tabs(
        ["🌡️ Температура", "💨 Вітер", "💧 Вологість і тиск", "☀️ Сонце, хмари, опади"]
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
            dir_input("WindGustDir", "Напрямок найсильнішого пориву")
            dir_input("WindDir9am", "Напрямок вітру о 9:00")
            dir_input("WindDir3pm", "Напрямок вітру о 15:00")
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
                "Чи був дощ сьогодні?", ["No", "Yes", UNKNOWN], key="RainToday",
                format_func=lambda v: {"No": "Ні", "Yes": "Так"}.get(v, v),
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
    st.subheader("🔮 Прогноз")
    clicked = st.button("Спрогнозувати погоду на завтра", type="primary", use_container_width=True)

    if clicked:
        input_df = collect_input()
        pred, proba_yes, X = predict(input_df)
        st.session_state["last_result"] = (input_df, pred, proba_yes, X)

    if "last_result" in st.session_state:
        input_df, pred, proba_yes, X = st.session_state["last_result"]
        if pred == "Yes":
            st.markdown(
                f"""<div class="result-card rain"><h2>🌧️ Завтра очікується дощ</h2>
                <p>RainTomorrow = <b>Yes</b> · ймовірність дощу <b>{proba_yes:.1%}</b></p></div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="result-card dry"><h2>☀️ Завтра без дощу</h2>
                <p>RainTomorrow = <b>No</b> · ймовірність, що дощу не буде, <b>{1 - proba_yes:.1%}</b></p></div>""",
                unsafe_allow_html=True,
            )

        m1, m2 = st.columns(2)
        m1.metric("Ймовірність дощу", f"{proba_yes:.1%}")
        m2.metric("Ймовірність без дощу", f"{1 - proba_yes:.1%}")
        st.progress(float(proba_yes), text="Шкала ймовірності дощу")
        st.caption(
            "Ймовірність — це частка дерев Random Forest, що проголосували за «Yes». "
            "Поріг класифікації: 50%."
        )

        with st.expander("🔍 Як пройшли дані через препроцесинг"):
            st.markdown("**1. Сирі дані від користувача** (NaN — пропуски)")
            st.dataframe(input_df.T.rename(columns={0: "значення"}).astype(str), use_container_width=True)
            st.markdown(
                "**2. Після імпутації та MinMax-масштабування** — числові ознаки в діапазоні [0, 1]"
            )
            st.dataframe(X[numeric_cols].T.rename(columns={0: "значення"}), use_container_width=True)
            st.markdown("**3. Після One-Hot кодування** — активні (=1) категорії")
            active = X[encoded_cols].iloc[0]
            st.write(", ".join(f"`{c}`" for c in active[active == 1].index))
            st.caption(f"Разом у модель подано {X.shape[1]} ознак.")
    else:
        st.info("Заповніть дані зліва та натисніть кнопку, щоб отримати прогноз.")

st.divider()
with st.expander("📊 Які ознаки найважливіші для моделі"):
    importances = (
        pd.Series(model.feature_importances_, index=model.feature_names_in_)
        .sort_values(ascending=False)
        .head(12)
        .sort_values()
    )
    st.bar_chart(importances, horizontal=True, color="#2a5298")
    st.caption("Feature importance Random Forest (зменшення нечистоти Джині), топ-12 ознак.")
