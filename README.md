# 🌦️ Aussie Rain Prediction — Streamlit

Streamlit-застосунок, що прогнозує, чи піде завтра дощ в Австралії (`RainTomorrow`), за сьогоднішніми погодними спостереженнями. Використовується модель **Random Forest**, навчена на датасеті `weatherAUS.csv` за матеріалами лекції «Дерева рішень та випадкові ліси».

Протестувати застосунок можна за посиланням: **<посилання на Streamlit Cloud>**

Якщо застосунок пише "This app has gone to sleep due to inactivity", натисніть "Yes, get this app back up!" і зачекайте приблизно пів хвилини.

## Структура проєкту

- **models/aussie_rain_tree.joblib** — словник з усім потрібним для інференсу: `model` (RandomForestClassifier), `imputer` (SimpleImputer), `scaler` (MinMaxScaler), `encoder` (OneHotEncoder), а також `input_cols`, `numeric_cols`, `categorical_cols`, `encoded_cols`.
- **app.py** — основний файл застосунку Streamlit.
- **requirements.txt** — потрібні Python-пакети.
- **.streamlit/config.toml** — тема оформлення.

## Потік даних

1. Користувач вводить погодні дані: локацію, температуру, вітер, вологість, тиск, хмарність та опади. Відсутні вимірювання можна позначити на бічній панелі, а для категоріальних ознак обрати «Невідомо».
2. Після натискання кнопки дані збираються в `DataFrame` і проходять через функцію `preprocess`:
   - **імпутація** пропусків у числових ознаках (`imputer.transform`, середні з тренувального набору);
   - **масштабування** числових ознак у діапазон [0, 1] (`scaler.transform`);
   - **one-hot кодування** категоріальних ознак (`encoder.transform`).
3. Підготовлені 119 ознак подаються в `model.predict` та `model.predict_proba`.
4. Застосунок показує прогноз (Yes/No) та його ймовірність, а також проміжні результати препроцесингу.
