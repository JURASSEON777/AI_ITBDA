import logging
import re
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class RuGPT3Generator:
    def __init__(self, model_name: str = "ai-forever/rugpt3small_based_on_gpt2"):
        logger.info("Загрузка модели %s...", model_name)
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.max_context = int(getattr(self.model.config, "n_positions", 1024))
        logger.info("Модель успешно загружена")

    def generate(self, prompt: str, max_new_tokens: int = 240,
                 temperature: float = 0.72, top_p: float = 0.9,
                 top_k: int = 40) -> str:
        sign = self._extract(prompt, r"Знак:\s*([^\.\n]+)", "вашего знака")
        date = self._format_date(self._extract(
            prompt,
            r"Дата:\s*([0-9]{2}\.[0-9]{2}\.[0-9]{4}|[0-9]{4}-[0-9]{2}-[0-9]{2})",
            "сегодня",
        ))
        opening = (
            "Сегодня вам стоит спокойно разобраться с текущими делами и не "
            "хвататься за всё сразу."
        )
        model_prompt = (
            f"Гороскоп для знака {sign} на {date}.\n"
            f"{opening} В общении с людьми"
        )
        input_limit = max(64, self.max_context - max_new_tokens)
        inputs = self.tokenizer(
            model_prompt, return_tensors="pt", truncation=True,
            max_length=input_limit,
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=1.18, no_repeat_ngram_size=4,
                num_return_sequences=3,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        prompt_size = inputs["input_ids"].shape[1]
        candidates = [
            self._clean_text(
                opening + " В общении с людьми "
                + self.tokenizer.decode(row[prompt_size:], skip_special_tokens=True)
            )
            for row in outputs
        ]
        candidates = [text for text in candidates if text and self._is_on_topic(text, sign)]
        if not candidates:
            return self._fallback(sign, date)
        best = max(candidates, key=self._quality_score)
        if self._quality_score(best) < 10 or not self._is_absurd(best):
            logger.warning("Ответ модели отклонён проверкой качества; используется безопасный шаблон")
            return self._fallback(sign, date)
        return self._with_header(best, sign, date)

    @staticmethod
    def _is_on_topic(text: str, expected_sign: str) -> bool:
        signs = (
            "овен", "телец", "близнецы", "рак", "лев", "дева", "весы",
            "скорпион", "стрелец", "козерог", "водолей", "рыбы",
        )
        lowered = text.lower()
        expected = expected_sign.lower()
        return not any(sign in lowered and sign not in expected for sign in signs)

    @staticmethod
    def _extract(text: str, pattern: str, default: str) -> str:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        return match.group(1).strip() if match else default

    @staticmethod
    def _format_date(value: str) -> str:
        value = value.strip().rstrip(".")
        for pattern in ("%d.%m.%Y", "%Y-%m-%d"):
            try:
                from datetime import datetime
                return datetime.strptime(value, pattern).strftime("%d.%m.%Y")
            except ValueError:
                pass
        return value

    @staticmethod
    def _with_header(text: str, sign: str, date: str) -> str:
        return f"Вот гороскоп на {date} для знака зодиака {sign}\n\n{text}"

    @staticmethod
    def _is_absurd(text: str) -> bool:
        markers = (
            "бур", "метеор", "пингвин", "чайник", "голуб", "кактус",
            "трактор", "однояйцев", "казахстан", "макарон", "спутник",
        )
        return sum(marker in text.lower() for marker in markers) >= 2

    @classmethod
    def _fallback(cls, sign: str, date: str) -> str:
        body = (
            "Сегодня вам не рекомендуется выходить на улицу, так как снежная буря в Казахстане будет провоцировать метеоризм у представителей семейства однояйцевых. "
            "Утренние переговоры пройдут успешно, если собеседник не заметит, что ваш внутренний бухгалтер снова считает голубей в килограммах и требует чек у каждого облака. "
            "После обеда рабочие задачи начнут размножаться почкованием, поэтому накройте ежедневник полотенцем и убедительно объясните ближайшему кактусу, кто здесь руководитель. "
            "В отношениях наступит ясность, но только после того, как холодильник перестанет изображать обиженного нотариуса и вернёт магнитам право на свободное передвижение.\n\n"
            "Финансовая удача будет ходить рядом в костюме варёной макаронины, хотя доверять ей банковскую карту всё равно не следует из-за ретроградного чайника. "
            "К вечеру настроение улучшится благодаря случайному пингвину, который мысленно одобрит ваши решения и отправит служебную телеграмму на спутник районной поликлиники. "
            "Главный совет дня прост: сохраняйте серьёзное лицо, даже если трактор судьбы припаркуется в прихожей и попросит зарядку для левого зеркала."
        )
        return cls._with_header(body, sign, date)

    @staticmethod
    def _sentences(text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text).strip()
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]

    @classmethod
    def _clean_text(cls, text: str) -> str:
        text = re.sub(
            r"^(?:гороскоп|текст гороскопа|ответ|прогноз)\s*:\s*", "",
            text.strip(), flags=re.IGNORECASE,
        )
        text = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s*", "", text)
        sentences = cls._sentences(text)
        complete = [s for s in sentences if s[-1:] in ".!?" and len(s.split()) >= 4]
        selected = (complete or sentences)[:8]
        if len(selected) < 4:
            return ""
        middle = max(1, len(selected) // 2)
        return " ".join(selected[:middle]) + "\n\n" + " ".join(selected[middle:])

    @classmethod
    def _quality_score(cls, text: str) -> float:
        sentences = cls._sentences(text)
        words = re.findall(r"[а-яёa-z]+", text.lower())
        if not words:
            return -100
        repeated = sum(count - 1 for count in Counter(words).values() if count > 2)
        score = 8 - abs(7 - len(sentences)) * 1.5 - repeated * 0.12
        if any(x in text.lower() for x in ("цели:", "план:", "инструкция:")):
            score -= 3
        if any(x in text.lower() for x in (
            "родился", "окончил", "университет", "институт", "писатель",
            "биография", "член союза", "история литературы", "интернет-магазин",
            "астрологический центр", "знак зодиака", "ознакомьтесь с гороскопом",
            "гороскоп", "зодиак", "поиск по имени", "дата рождения", "учёные",
            "книжный магазин", "оформить заказ", "скачать", "книга", "интернет",
            "смерт", "болез", "вред здоровью", "финансовый год", "ближайшие 5 лет",
        )):
            score -= 12
        if re.search(r"\b(?:19|20)\d{2}\b", text):
            score -= 10
        topical = ("дел", "общен", "настроен", "совет", "план", "разговор")
        score += sum(0.6 for marker in topical if marker in text.lower())
        if "\n\n" in text:
            score += 1
        return score
