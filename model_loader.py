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
        :param prompt: входной текст (инструкция + пример + запрос)
        :param max_new_tokens: максимальное количество новых токенов
        :return: сгенерированный текст (продолжение промпта)
        """
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # детерминированно
                    num_beams=4,  # небольшой beam search
                    repetition_penalty=1.1,  # лёгкий штраф за повторы
                    no_repeat_ngram_size=4,  # не повторяем длинные фразы
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # Декодируем только новые токены (без промпта)
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            text = generated_text.strip()

            # Фильтр типичных анкетных началов
            bad_starts = [
                "Дата рождения", "Возраст", "Место рождения",
                "Место работы", "Контактный телефон", "Образование"
            ]
            for bp in bad_starts:
                if text.startswith(bp):
                    lines = text.splitlines()
                    text = "\n".join(lines[1:]).strip()
                    break

            # Грубая нарезка хотя бы на два абзаца
            paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
            if len(paragraphs) < 2:
                sentences = [s.strip() for s in text.split(".") if s.strip()]
                if sentences:
                    mid = max(len(sentences) // 2, 1)
                    p1 = ". ".join(sentences[:mid]) + "."
                    p2 = ". ".join(sentences[mid:]) + ("." if len(sentences) > mid else "")
                    text = p1 + ("\n" + p2 if p2.strip() else "")
                else:
                    text = text.strip()

            return text or "Не удалось сгенерировать подходящий гороскоп."

        except Exception as e:
            logger.error(f"Ошибка генерации: {e}")
            return "Извините, не удалось сгенерировать ответ."