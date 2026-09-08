import hashlib
import html
import logging
import re
from collections import Counter
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class RuGPT3Generator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        logger.info("Загрузка модели %s...", model_name)
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
        )
        self.model.to(self.device)
        self.model.eval()
        self.max_context = int(getattr(self.model.config, "n_positions", 1024))
        logger.info("Модель успешно загружена")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 240,
        temperature: float = 0.82,
        top_p: float = 0.94,
        top_k: int = 60,
    ) -> str:
        sign = self._extract(prompt, r"Знак:\s*([^\.\n]+)", "неизвестный")
        date = self._format_date(self._extract(
            prompt,
            r"Дата:\s*([0-9]{2}\.[0-9]{2}\.[0-9]{4}|[0-9]{4}-[0-9]{2}-[0-9]{2})",
            "сегодня",
        ))
        seed = self._seed(sign, date)
        messages = [
            {
                "role": "system",
                "content": (
                    "Ты пишешь сюрреалистические абсурдные гороскопы на русском языке. "
                    "Строго выполняй формат. Максимизируй нелепость и сумбур, сохраняя "
                    "грамматику и законченность. Не используй готовые цитаты, списки, "
                    "заголовки или сведения о реальных людях. Не пиши обычные советы "
                    "про карьеру, успех, цели, саморазвитие или отношения."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Создай уникальный гороскоп для знака {sign} на {date}. Напиши ровно "
                    "семь законченных предложений. Текст должен быть единым и связным, но "
                    "каждое предложение обязано соединять причинной связью минимум три "
                    "семантически несовместимых конкретных предмета, существа, места или "
                    "физических явления. Причины должны быть заведомо невозможными и комично "
                    "бессмысленными. Не объясняй метафоры, не возвращайся к нормальной логике, "
                    "не повторяй формулировки и не упоминай другие знаки. Верни только текст."
                ),
            },
        ]
        model_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        candidates: list[str] = []
        # Seed зависит только от даты и знака. Повтор той же пары воспроизводим,
        # изменение любого параметра полностью меняет последовательность сэмплирования.
        for attempt in range(2):
            torch.manual_seed(seed + attempt)
            candidates.extend(self._sample_candidates(
                model_prompt=model_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            ))
            if any(
                len(self._sentences(text)) >= 6 and self._sign_consistent(text, sign)
                for text in candidates
            ):
                break

        candidates = [
            text for text in candidates
            if text and self._sign_consistent(text, sign)
        ]
        if not candidates:
            raise RuntimeError("Модель не вернула ни одного законченного предложения")

        best = max(candidates, key=self._quality_score)
        body = self._format_body(best)
        if len(self._sentences(body)) < 4:
            raise RuntimeError("Модель не смогла сформировать достаточно связный текст")
        return f"Вот гороскоп на {date} для знака зодиака {sign}\n\n{body}"

    def _sample_candidates(
        self,
        model_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> list[str]:
        input_limit = max(64, self.max_context - max_new_tokens)
        inputs = self.tokenizer(
            model_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=input_limit,
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=1.16,
                no_repeat_ngram_size=4,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        prompt_size = inputs["input_ids"].shape[1]
        return [
            self._clean_text(self.tokenizer.decode(row[prompt_size:], skip_special_tokens=True))
            for row in outputs
        ]

    @staticmethod
    def _seed(sign: str, date: str) -> int:
        digest = hashlib.sha256(f"{sign.lower()}|{date}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % (2**63 - 1)

    @staticmethod
    def _sign_consistent(text: str, expected_sign: str) -> bool:
        patterns = {
            "овен": r"\b(?:овен|овна|овну|овном|овны|овнов|овнам|овнами|овнах)\b",
            "телец": r"\b(?:телец|тельца|тельцу|тельцом|тельцы|тельцов|тельцам|тельцами|тельцах)\b",
            "близнецы": r"\b(?:близнецы|близнецов|близнецам|близнецами|близнецах)\b",
            "рак": r"\b(?:рак|рака|раку|раком|раке|раки|раков|ракам|раками|раках)\b",
            "лев": r"\b(?:лев|льва|льву|львом|льве|львы|львов|львам|львами|львах)\b",
            "дева": r"\b(?:дева|девы|деве|деву|девой|девам|девами|девах)\b",
            "весы": r"\b(?:весы|весов|весам|весами|весах)\b",
            "скорпион": r"\bскорпион(?:а|у|ом|е|ы|ов|ам|ами|ах)?\b",
            "стрелец": r"\b(?:стрелец|стрельца|стрельцу|стрельцом|стрельце|стрельцы|стрельцов|стрельцам|стрельцами|стрельцах)\b",
            "козерог": r"\bкозерог(?:а|у|ом|е|и|ов|ам|ами|ах)?\b",
            "водолей": r"\b(?:водолей|водолея|водолею|водолеем|водолее|водолеи|водолеев|водолеям|водолеями|водолеях)\b",
            "рыбы": r"\b(?:рыбы|рыб|рыбам|рыбами|рыбах)\b",
        }
        lowered = text.lower()
        expected = expected_sign.lower()
        return not any(
            re.search(pattern, lowered)
            for sign, pattern in patterns.items()
            if sign != expected
        )

    @staticmethod
    def _extract(text: str, pattern: str, default: str) -> str:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        return match.group(1).strip() if match else default

    @staticmethod
    def _format_date(value: str) -> str:
        value = value.strip().rstrip(".")
        for pattern in ("%d.%m.%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(value, pattern).strftime("%d.%m.%Y")
            except ValueError:
                pass
        return value

    @staticmethod
    def _sentences(text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text).strip()
        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", normalized)
            if sentence.strip()
        ]

    @classmethod
    def _clean_text(cls, text: str) -> str:
        text = html.unescape(text)
        text = re.sub(
            r"^(?:гороскоп|текст гороскопа|ответ|прогноз)\s*:\s*",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        )
        text = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s*", "", text)
        sentences = cls._sentences(text)
        complete = [
            sentence
            for sentence in sentences
            if sentence[-1:] in ".!?" and len(sentence.split()) >= 4
        ]
        return " ".join(complete[:7])

    @classmethod
    def _format_body(cls, text: str) -> str:
        sentences = cls._sentences(text)[:7]
        if not sentences:
            return ""
        middle = max(1, len(sentences) // 2)
        return " ".join(sentences[:middle]) + "\n\n" + " ".join(sentences[middle:])

    @classmethod
    def _quality_score(cls, text: str) -> float:
        sentences = cls._sentences(text)
        words = re.findall(r"[а-яёa-z]+", text.lower())
        if not words:
            return -100
        repeated = sum(count - 1 for count in Counter(words).values() if count > 2)
        score = 12 - abs(7 - len(sentences)) * 2 - repeated * 0.15
        if len(set(words)) / len(words) < 0.55:
            score -= 4
        if any(marker in text.lower() for marker in (
            "родился", "окончил", "институт", "биография", "список литературы",
        )):
            score -= 8
        return score
