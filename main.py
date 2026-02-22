from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

generator = pipeline("text-generation", model="sberbank-ai/rugpt3medium_based_on_gpt2")
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")


def extract_film_titles(generated_text: str) -> list:
    """Извлекает названия фильмов из сгенерированного текста"""
    if not generated_text:
        return []

    # Ищем названия в кавычках
    titles = re.findall(r'«([^»]{2,100})»', generated_text)

    # Если нашли хотя бы одно название
    if titles:
        return titles[:3]  # Возвращаем максимум 3

    # Если не нашли в кавычках, ищем по строкам
    lines = generated_text.strip().split('\n')
    titles = []
    for line in lines:
        line = line.strip()
        # Проверяем, что строка похожа на название (не слишком длинная и не пустая)
        if line and len(line) < 100 and not line.startswith(('Посоветуй', 'Напиши', 'Фильм')):
            titles.append(line)
        if len(titles) >= 3:
            break

    return titles if titles else ["Не удалось определить названия фильмов"]


def generate_recommendations(mood):
    """Генерирует рекомендации 3 фильмов"""
    prompt = (f"Посоветуй 3 популярных фильма для человека, у которого {mood} настроение. "
              f"Перечисли только названия фильмов в формате: 1. «Название» 2. «Название» 3. «Название». "
              f"Без описаний и дополнительных комментариев.")

    inputs = tokenizer(prompt, return_tensors="pt", max_length=100, truncation=True)
    outputs = model.generate(
        **inputs,
        max_length=150,
        do_sample=True,
        top_p=0.8,
        temperature=0.7,
        num_return_sequences=1,
        pad_token_id=tokenizer.eos_token_id
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Убираем промпт из результата
    generated_part = text[len(prompt):].strip()

    return generated_part


def get_movie_description(movie_title):
    """Генерирует краткое описание для фильма"""
    prompt = f"Напиши краткое описание фильма «{movie_title}» в одном предложении."

    inputs = tokenizer(prompt, return_tensors="pt", max_length=50, truncation=True)
    outputs = model.generate(
        **inputs,
        max_length=80,
        do_sample=True,
        top_p=0.7,
        temperature=0.6,
        num_return_sequences=1,
        pad_token_id=tokenizer.eos_token_id
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    description = text[len(prompt):].strip()

    # Очищаем описание от лишних символов
    description = re.sub(r'[«»"]', '', description)
    description = description.split('.')[0] + '.'  # Берем только первое предложение

    return description if len(description) > 10 else "Описание временно недоступно"


@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""
    mood_message = ""
    analysis_result = ""
    generated_raw = ""

    # Данные для 3 фильмов
    movies = []

    if request.method == "POST":
        user_text = request.form["message"]

        # Анализ настроения
        sentiment_result = sentiment_analyzer(user_text)[0]
        label = sentiment_result["label"]
        confidence = sentiment_result["score"]

        # Определяем настроение
        if label == "POSITIVE":
            mood = "хорошее"
            mood_icon = "😊"
            mood_description = "отличное"
        elif label == "NEGATIVE":
            mood = "плохое"
            mood_icon = "😔"
            mood_description = "грустное"
        else:
            mood = "нейтральное"
            mood_icon = "😐"
            mood_description = "спокойное"

        # Формируем сообщение о настроении
        mood_message = f"{mood_icon} Ваше настроение: {mood_description} (уверенность: {confidence:.1%})"

        # Генерируем рекомендации фильмов
        raw_recommendations = generate_recommendations(mood)
        generated_raw = raw_recommendations

        # Извлекаем названия фильмов
        film_titles = extract_film_titles(raw_recommendations)

        # Если не удалось извлечь названия, используем запасной вариант
        if not film_titles or film_titles == ["Не удалось определить названия фильмов"]:
            # Запасные рекомендации на основе настроения
            fallback_movies = {
                "хорошее": ["«1+1»", "«Назад в будущее»", "«Великий Гэтсби»"],
                "плохое": ["«Достучаться до небес»", "«Жизнь прекрасна»", "«Форрест Гамп»"],
                "нейтральное": ["«Интерстеллар»", "«Начало»", "«Матрица»"]
            }
            film_titles = fallback_movies.get(mood, fallback_movies["нейтральное"])

        # Создаем список фильмов с описаниями
        for i, title in enumerate(film_titles[:3], 1):
            # Очищаем название от кавычек для описания
            clean_title = title.strip('«»"')
            description = get_movie_description(clean_title)

            movies.append({
                'number': i,
                'title': title,
                'description': description
            })

        # Формируем общую рекомендацию
        if movies:
            recommendation = f"По вашему настроению я подобрал {len(movies)} фильма:"

        # Сохраняем техническую информацию для отладки (можно скрыть в продакшене)
        analysis_result = f"Анализ: {sentiment_result}"

        # Для отладки можно закомментировать
        # generated_raw = f"Сырой ответ модели: {raw_recommendations}"

    return render_template(
        "index.html",
        mood_message=mood_message,
        recommendation=recommendation,
        movies=movies,
        user_text=user_text,
        analysis_result=analysis_result,
        generated_raw=generated_raw
    )


if __name__ == "__main__":
    app.run(debug=True)