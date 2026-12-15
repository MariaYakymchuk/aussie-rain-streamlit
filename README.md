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

## Локальний запуск

Модель перезбережено під **scikit-learn 1.7.2**, і ця версія зафіксована в `requirements.txt` (pickle-файли sklearn залежать від версії). Потрібен Python 3.10–3.14.

> Оригінальний `aussie_rain_tree.joblib` з матеріалів курсу був збережений зі scikit-learn 1.3.2, а ця версія не встановлюється на нових Python (3.13+). Тому модель конвертовано: починаючи з sklearn 1.4 дерева класифікації зберігають у листках частки класів, а не кількості, тож значення листків нормалізовано. Прогнози конвертованої моделі збігаються з оригінальною на 5000 випадкових прикладах (різниця ймовірностей < 1e-15).

```bash
git clone https://github.com/<your-username>/aussie-rain-streamlit.git
cd aussie-rain-streamlit
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Застосунок буде доступний за адресою `http://localhost:8501`.

## Деплой на Streamlit Community Cloud

1. Запуште репозиторій на GitHub (публічний).
2. На [share.streamlit.io](https://share.streamlit.io) натисніть **Create app**, вкажіть репозиторій, гілку `main` і файл `app.py`.
3. Натисніть **Deploy**.
