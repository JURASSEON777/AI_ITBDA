from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
from model_loader import RuGPT3Generator
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RuGPT3 API")

# Глобальная переменная для модели (загружается при старте)
generator = None

class GenerateRequest(BaseModel):
    zodiac_sign: str
    date: str
    max_tokens: int = 100  # примерно 3-4 предложения

class GenerateResponse(BaseModel):
    response: str

def build_horoscope_prompt(zodiac_sign: str, date: str) -> str:
    return f"""
Ты — максимально накуренный гадальщик, говорящий по-русски.
Твоя задача — сделать сжатый и краткий гороскоп одним абзацем (максимум 4 предложения) для знака зодиака {zodiac_sign} на {date}.
Используй больше сумбурных и странных выражений в своём прогнозе, говори максимально неформально и расслабленно.
Сформулируй общий прогноз одним абзацем без разделения на категории.
Обязательно используй хотя бы один раз конструкции вроде: "Сегодня тебя ждёт ...", "Есть риск ...", "Есть возможность ...", "Может внезапно ...".
Не повторяй одно и то же слово много раз подряд.
Не упоминай, что ты модель или ИИ, просто говори, как человек.
Гороскоп:
""".strip()


def validate_horoscope_structure(text: str) -> bool:
    # 1 абзац
    if "\n\n" in text:
        return False
    # не больше 4 предложений (грубая эвристика по точкам/воскл./вопрос.)
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) > 4:
        return False
    return True

@app.on_event("startup")
async def load_model():
    """Загружаем модель при старте сервера"""
    global generator
    logger.info("Инициализация модели...")
    # Здесь можно указать другую модель, если нужно
    generator = RuGPT3Generator(model_name="ai-forever/rugpt3small_based_on_gpt2")
    logger.info("Модель готова к работе.")

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """
    Эндпоинт для генерации текста.
    Генерация выполняется в фоновом потоке, чтобы не блокировать asyncio.
    """
    if generator is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")

    try:
        # Запускаем синхронную генерацию в отдельном потоке
        result = await asyncio.to_thread(
            generator.generate,
            prompt=request.prompt,
            max_new_tokens=request.max_tokens
        )
        return GenerateResponse(response=result)
    except Exception as e:
        logger.error(f"Ошибка при генерации: {e}")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера")

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == '__api__':
    try:
        # asyncio.run(main())
        import uvicorn
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8080,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print('Выключение...')