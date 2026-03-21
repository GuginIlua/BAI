import re
from datetime import datetime, date
import requests
import sqlite3
import spacy
import joblib

user_id = 1
user_states = {}

nlp = spacy.load("ru_core_news_sm")

try:
    intent_pipeline = joblib.load("intent_model.pkl")
except:
    print("Модель не найдена")

class DialogState:
    START = "start"
    WAIT_CITY = "wait_city"

API_KEY = "cbbaa75e13858b4866f72604a17458f4"

def init_db():
    conn = sqlite3.connect("bot.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY,
            name TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            user_input TEXT,
            bot_response TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_user(user_id, name):
    conn = sqlite3.connect("bot.db")
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO users (user_id, name) VALUES (?, ?)",
        (user_id, name)
    )
    conn.commit()
    conn.close()

def get_user(user_id):
    conn = sqlite3.connect("bot.db")
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM users WHERE user_id=?", (user_id,))
    result = cursor.fetchone()
    conn.close()
    return result[0] if result else None

def log_to_db(user_input, bot_response):
    conn = sqlite3.connect("bot.db")
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    cursor.execute(
        "INSERT INTO logs (timestamp, user_input, bot_response) VALUES (?, ?, ?)",
        (timestamp, user_input, bot_response)
    )
    conn.commit()
    conn.close()

def set_state(user_id, state):
    user_states[user_id] = state

def get_state(user_id):
    return user_states.get(user_id, DialogState.START)

def get_weather(city):
    url = "https://api.weatherstack.com/current"
    params = {
        "access_key": API_KEY,
        "query": city,
        "units": "m",
        "lang": "ru"
    }
    try:
        response = requests.get(url, params=params, timeout=5)
    except requests.exceptions.RequestException as e:
        return f"Ошибка соединения: {e}"

    if response.status_code != 200:
        return "Не удалось получить данные о погоде."

    data = response.json()
    if "current" not in data:
        return "Не удалось найти город или получить погоду."

    current = data["current"]
    temp = current.get("temperature", "N/A")
    description_list = current.get("weather_descriptions", [])
    description = description_list[0] if description_list else "N/A"
    wind_speed = current.get("wind_speed", "N/A")

    return f"Погода в городе {city}:\n Температура: {temp}°C\n Описание: {description}\n Скорость ветра: {wind_speed} м/с"

class ChatBot:
    def __init__(self):
        self.name = None
        self.exit_flag = False
        self.name = get_user(user_id)

    def predict_intent(self, message):
        intent = intent_pipeline.predict([message])[0]
        proba = max(intent_pipeline.predict_proba([message])[0])

        print(f"TEST: {intent}, {proba}")

        if proba < 0.25:
            return "unknown"
        return intent

    def handle_greet(self, message):
        if self.name:
            return f"Здравствуйте, {self.name}!"
        return "Здравствуйте!"

    def handle_farewell(self, message):
        self.exit_flag = True
        return "До свидания!"

    def handle_weather(self, message):
        city = extract_city(message)
        if city != "NotFound":
            return get_weather(city)
        else:
            set_state(user_id, DialogState.WAIT_CITY)
            return "В каком городе вас интересует погода?"

    def handle_mood(self, message):
        return "Настроение прекрасно!"

    def handle_day(self, message):
        td = date.today()
        return f"Сегодняшняя дата: {td}"

    def handle_set_name(self, message):
        match = re.search(r"меня зовут ([а-яА-Яa-zA-Z\-]+)|моё имя ([а-яА-Яa-zA-Z\-]+)|я ([а-яА-Яa-zA-Z\-]+)", message, re.IGNORECASE)
        if match:
            name = next(g for g in match.groups() if g is not None)
            self.name = name
            save_user(1, name)
            return f"Приятно познакомиться, {self.name}!"
        return "Не понял, как вас зовут."

    def handle_addition(self, message):
        match = re.search(r"(\d+)\s*\+\s*(\d+)", message)
        if match:
            a = float(match.group(1))
            b = float(match.group(2))
            return f"Должно быть: {a + b}"
        return "Не смог распознать выражение."

    def handle_subs(self, message):
        match = re.search(r"(\d+)\s*-\s*(\d+)", message)
        if match:
            a = float(match.group(1))
            b = float(match.group(2))
            return f"Должно быть: {a - b}"
        return "Не смог распознать выражение."

    def handle_unknown(self, message):
        return "Ни слова не понял"


    def process(self, message):
        intent = self.predict_intent(message)
        if intent is None:
            return self.fallback_regex(message)
        handlers = {
            "greet": self.handle_greet,
            "farewell": self.handle_farewell,
            "weather": self.handle_weather,
            "mood": self.handle_mood,
            "day": self.handle_day,
            "set_name": self.handle_set_name,
            "addition": self.handle_addition,
            "subs": self.handle_subs,
            "unknown": self.handle_unknown,
        }
        handler = handlers.get(intent, self.handle_unknown)
        return handler(message)

def log_message(user, bot):
    with open("chat_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now()} USER: {user}\n")
        f.write(f"{datetime.now()} BOT: {bot}\n")

def extract_city(text):
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ in ["GPE", "LOC"]:
            return ent.lemma_
    return "NotFound"

def handle_message(user_id, text):
    state = get_state(user_id)

    if state == DialogState.WAIT_CITY:
        city = extract_city(text)
        set_state(user_id, DialogState.START)
        return get_weather(city)
    else:
        return bot.process(text)


if __name__ == "__main__":
    init_db()
    bot = ChatBot()

    while True:
        user_input = input("Вы: ")

        response = handle_message(user_id, user_input)

        log_message(user_input, response)
        log_to_db(user_input, response)
        print("Бот:", response)

        if bot.exit_flag:
            break