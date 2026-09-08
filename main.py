import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_loader import RuGPT3Generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

generator: RuGPT3Generator | None = None
generation_lock = asyncio.Semaphore(1)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=10, max_length=6000)
    max_tokens: int = Field(default=240, ge=64, le=320)
    temperature: float = Field(default=0.72, ge=0.3, le=1.2)
    top_p: float = Field(default=0.9, ge=0.5, le=1.0)
    top_k: int = Field(default=40, ge=1, le=100)


class GenerateResponse(BaseModel):
    response: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    global generator
    logger.info("Инициализация модели...")
    try:
        generator = await asyncio.to_thread(RuGPT3Generator)
        logger.info("Модель готова к работе")
        yield
    finally:
        generator = None
        logger.info("Завершение работы")


app = FastAPI(title="RuGPT3 API", lifespan=lifespan)


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    if generator is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")
    try:
        async with generation_lock:
            result = await asyncio.to_thread(
                generator.generate,
                prompt=request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
            )
        return GenerateResponse(response=result)
    except Exception:
        logger.exception("Ошибка при генерации")
        raise HTTPException(status_code=500, detail="Не удалось сгенерировать текст")


@app.get("/health")
async def health():
    if generator is None:
        raise HTTPException(status_code=503, detail="Модель не готова")
    return {"status": "ready"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("AI_HOST", "127.0.0.1"),
        port=int(os.getenv("AI_PORT", "8081")),
        reload=False,
        log_level="info",
    )
