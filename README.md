# 🌦️ Aussie Rain Prediction with Streamlit

A Streamlit app that predicts whether it will rain tomorrow in Australia (`RainTomorrow`) from today's weather. It uses a **Random Forest** model trained on `weatherAUS.csv`, based on the lecture "Decision Trees and Random Forests".

Try the app here: **<Streamlit Cloud link>**

If the app says "This app has gone to sleep due to inactivity", press "Yes, get this app back up!" and wait about 30 seconds.

## Project structure

- **models/aussie_rain_tree.joblib**: a dict with everything needed to make a prediction: `model` (RandomForestClassifier), `imputer` (SimpleImputer), `scaler` (MinMaxScaler), `encoder` (OneHotEncoder), and the lists `input_cols`, `numeric_cols`, `categorical_cols`, `encoded_cols`.
- **app.py**: the Streamlit app.
- **requirements.txt**: the Python packages you need.
- **.streamlit/config.toml**: the app's colours.

## How the data flows

1. The user enters the weather: location, temperature, wind, humidity, pressure, clouds and rain. In the sidebar, you can mark values you don't have. For categories (wind direction, rain today) you can choose "Unknown".
2. When the user presses the button, the data goes into a `DataFrame` and through the `preprocess` function:
   - **imputation**: fill missing numbers with the average from the training data (`imputer.transform`);
   - **scaling**: put numbers in the range 0 to 1 (`scaler.transform`);
   - **one-hot encoding**: turn categories into 0/1 columns (`encoder.transform`).
3. The 119 prepared features go into `model.predict` and `model.predict_proba`.
4. The app shows the forecast (Yes/No) and its probability. It also shows the data after each preparation step.
