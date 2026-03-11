import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RuGPT3Generator:
    def __init__(self, model_name: str = "ai-forever/rugpt3small_based_on_gpt2"):
        """
        Инициализация модели и токенизатора.
        Модель загружается один раз и работает на CPU.
        """
        logger.info(f"Загрузка модели {model_name}...")
        self.device = torch.device("cpu")

        # Токенизатор
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Устанавливаем pad_token, если его нет (для генерации)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Модель
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Модель успешно загружена.")

    def generate(self, prompt: str, max_new_tokens: int = 100) -> str:
        """
        Генерация текста по промпту.
        :param prompt: входной текст (например, "Сделай гороскоп для Овен на 26.02.2026")
        :param max_new_tokens: максимальное количество новых токенов (примерно 100 токенов = 3-4 предложения)
        :return: сгенерированный текст (продолжение промпта)
        """
        try:
            # Токенизация входного текста
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512  # ограничиваем длину истории, чтобы не выйти за контекст модели
            ).to(self.device)

            # Генерация
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,  # включаем семплинг для разнообразия
                    temperature=0.7,  # температура (чем выше, тем креативнее)
                    top_p=0.6,  # nucleus sampling
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    no_repeat_ngram_size=3,  # избегаем повторов фраз
                )

            # Декодируем только новые токены (без промпта)
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            return generated_text.strip()

        except Exception as e:
            logger.error(f"Ошибка генерации: {e}")
            return "Извините, не удалось сгенерировать ответ."