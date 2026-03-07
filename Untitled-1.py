import re
from datetime import datetime, date
import requests
import sqlite3
import spacy
import spacy

days = 0

nlp = spacy.load("ru_core_news_sm")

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

class ChatBot:
    def __init__(self):
        self.name = None
        self.patterns = []
        self.exit_flag = False     
        self.register_patterns()
        self.name = get_user(1)

    def register_patterns(self):
        self.patterns = [
            (re.compile(r"^(привет|здравствуйте|добрый день)$", re.IGNORECASE), self.greet),
            (re.compile(r"^(пока|до свидания)$", re.IGNORECASE), self.farewell),
            (re.compile(r"погода в ([а-яА-Яa-zA-Z\-]+)", re.IGNORECASE), self.weather),
            (re.compile(r"как (у тебя )?дела", re.IGNORECASE), self.mood),
            (re.compile(r"какое сегодня число", re.IGNORECASE), self.day),
            (re.compile(r"меня зовут ([а-яА-Яa-zA-Z\-]+)", re.IGNORECASE), self.set_name),
            (re.compile(r"(\d+)\s*\+\s*(\d+)", re.IGNORECASE), self.addition),
            (re.compile(r"(\d+)\s*\-\s*(\d+)", re.IGNORECASE), self.subs)
        ]


    def get_weather(self,city):
        url = "https://api.weatherstack.com/current"
        params = {
           "access_key": API_KEY,
            "query": city,
            "units": "m",
            "lang": "ru",
            "forecast_days": days
        }
        try:
            response = requests.get(url, params=params, timeout=5)
        except requests.exceptions.RequestException as e:
            return f"Ошибка соединения: {e}"

        if response.status_code != 200:
            return "Не удалось получить данные о погоде."

        data = response.json()

        current = data["current"]
        temp = current.get("temperature")
        description_list = current.get("weather_descriptions", [])
        description = description_list[0]
        wind_speed = current.get("wind_speed")

        return f"Погода в городе {city}, {days}:\n Температура: {temp}°C\n Описание: {description}\n Скорость ветра: {wind_speed} м/с"

    def set_name(self, match):
        name = match.group(1)
        self.name = name
        save_user(1, name)
        return f"Приятно познакомиться, {self.name}!"

    def greet(self, match):
        if self.name:
            return f"Здравствуйте, {self.name}!"
        return "Здравствуйте!"

    def farewell(self, match):
        self.exit_flag = True
        return "До свидания!"

    def weather(self, match):
        city = match.group(1)
        return self.get_weather(city)
    def mood(self, match):
        return "Настроение прекрасно!"

    def day(self, match):
        td = date.today()
        return f"Сегодняшняя дата: {td}"

    def addition(self, match):
        a = float(match.group(1))
        b = float(match.group(2))
        return f"Долно быть: {a + b}"
    
    def subs(self, match):
        a = float(match.group(1))
        b = float(match.group(2))
        return f"Долно быть: {a - b}"

    def process(self, message):
        message = message.strip()
        for pattern, handler in self.patterns:
            match = pattern.search(message)
            if match:
                return handler(match)
        return "Ни слова не понял"

def log_message(user, bot):
    with open("chat_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now()} USER: {user}\n")
        f.write(f"{datetime.now()} BOT: {bot}\n")

def extract_city(text):

    doc = nlp(text)

    for ent in doc.ents:
        if ent.label_ in ["GPE", "LOC"]:
            return ent.lemma_

    return None

if __name__ == "__main__":
    init_db()
    bot = ChatBot()
    flag = 0
    while True:
        user_input = input("Вы: ")
        doc = nlp(user_input)

        for token in doc:
            if token.lemma_ == "погода":
                city = extract_city(user_input)
                user_input = token.lemma_ + " в " + city
                flag = 1

        # if flag == 1:
        #     for token in doc:
        #         if token.lemma_ == "завтра":
        #             days = 1
        #         if token.lemma_ == "послезавтра":
        #             days = 2

        response = bot.process(user_input)
        log_message(user_input, response)
        log_to_db(user_input, response)
        print("Бот:", response)

        if bot.exit_flag:    
            break          