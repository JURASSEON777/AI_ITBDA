from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from model_loader import RuGPT3Generator
import asyncio, logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# app = FastAPI(title="RuGPT3 API")

# Глобальная переменная для модели (загружается при старте)
generator = None

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 280  # примерно 3-4 предложения
    temperature: float= 0.85
    top_p: float = 0.92
    top_k: int = 50

class GenerateResponse(BaseModel):
    response: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    global generator
    logger.info("Инициализация модели...")
    generator = RuGPT3Generator(model_name="ai-forever/rugpt3small_based_on_gpt2")
    logger.info("Модель готова к работе")
    yield
    logger.info("Завершение работы")
    generator = None

app = FastAPI(title="RuGPT3 API", lifespan=lifespan)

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
            max_new_tokens=request.max_tokens,
	    temperature=request.temperature,
	    top_p=request.top_p,
	    top_k=request.top_k
        )
        return GenerateResponse(response=result)

    except Exception as e:
        logger.error(f"Ошибка при генерации: {e}")

        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера")

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == '__main__':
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
