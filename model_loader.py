import hashlib
import html
import logging
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from llama_cpp import Llama, LlamaGrammar

logger = logging.getLogger(__name__)

# Restrict the output format, not the model-generated events or vocabulary.
FORECAST_GRAMMAR = r'''
root ::= sentence "\n" sentence "\n" sentence "\n" sentence
sentence ::= address (" " word ","?){6,10} " " word "."
address ::= "Вы" | "Вам" | "Вас" | "Ваш" | "Ваша" | "Ваше" | "Ваши"
word ::= [а-яёА-ЯЁ]+ ("-" [а-яёА-ЯЁ]+)?
'''


class RuGPT3Generator:
    def __init__(self, model_path: str | None = None):
        default_path = (
            Path(__file__).resolve().parent.parent
            / "models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
        )
        path = Path(model_path or os.getenv(
            "MODEL_PATH",
            str(default_path),
        ))
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {path}")
        threads = max(1, int(os.getenv("MODEL_THREADS", "4")))
        logger.info("Загрузка GGUF-модели %s (%s потоков)...", path, threads)
        self.model = Llama(
            model_path=str(path),
            n_ctx=2048,
            n_threads=threads,
            n_threads_batch=threads,
            n_batch=256,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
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
                    "Пиши необычный и слегка абсурдный русский гороскоп, постоянно обращаясь "
                    "к читателю на «вы». Каждый прогноз должен быть понятным сам по себе. "
                    "Не объединяй предложения общим сюжетом и не используй рассказчика «я». "
                    "Описывай только будущие события этого дня. Запрещено прошедшее время: "
                    "не пиши «вы нашли», «вы встретили», «вы сделали» или «вам приснилось». "
                    "Используй формы будущего времени: «вас ждёт», «вы будете», «вы сделаете». "
                    "Соблюдай нормы русского языка, особенно согласование подлежащего «вы» "
                    "со сказуемым. Избегай общих фраз про энергию, удачу, перемены, проекты "
                    "и возможности. Перед ответом молча перечитай каждое предложение и "
                    "исправь падежи, предлоги и согласование. Используй только кириллицу, "
                    "не вставляй иностранные слова. Не добавляй пояснения."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Для знака {sign} на {date} придумай ровно четыре самостоятельных предложения-прогноза. "
                    "В каждом предложении от 8 до 12 слов, одна простая мысль. Всего не более 48 слов. "
                    "Каждое предложение должно предсказывать будущее и содержать глагол "
                    "будущего времени. Не описывай уже произошедшие события. "
                    "Каждый прогноз напрямую сообщает читателю, что необычного произойдёт "
                    "с ним или что ему стоит сделать. Обращайся к читателю словами «вы», "
                    "«вам», «вас» или «ваш» в каждом предложении. В каждом прогнозе "
                    "обязательно упоминай конкретный предмет, животное или место и одно "
                    "странное, слегка невозможное событие. Сохраняй понятный смысл, умеренный "
                    "юмор и грамотность. Не повторяй предметы, действия и начала предложений. "
                    "Каждое предложение — отдельная ситуация: новые предметы, персонажи, место и действие. "
                    "Не продолжай предыдущую ситуацию, не возвращай её персонажей и предметы. "
                    "Не используй ссылки на предыдущие предложения: «он», «она», «это», «затем», «после этого». "
                    "Каждое предложение должно быть понятно отдельно и в любом порядке. "
                    "Не называй дату и знак. Напиши только четыре предложения, каждое на отдельной строке, "
                    "без списка, вступления, рассуждений и пояснений."
                ),
            },
        ]

        candidates: list[str] = []
        # Seed зависит только от даты и знака. Повтор той же пары воспроизводим,
        # изменение любого параметра полностью меняет последовательность сэмплирования.
        for attempt in range(2):
            candidates.extend(self._sample_candidates(
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed + attempt,
                top_k=top_k,
            ))
            if any(
                self._is_target_answer(text)
                for text in candidates
            ):
                break

        candidates = [
            text for text in candidates
            if self._is_target_answer(text)
        ]
        if not candidates:
            raise RuntimeError("Модель не вернула ни одного законченного предложения")

        best = candidates[0]
        body = self._format_body(best)
        if len(self._sentences(body)) != 4:
            raise RuntimeError("Модель не смогла сформировать четыре законченных прогноза")
        return f"Вот гороскоп на {date} для знака зодиака {sign}\n\n{body}"

    def _sample_candidates(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
    ) -> list[str]:
        self.model.reset()
        self.model.set_seed(seed)
        result = self.model.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=1.16,
            seed=seed,
            grammar=LlamaGrammar.from_string(FORECAST_GRAMMAR, verbose=False),
        )
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise RuntimeError("Модель вернула ответ неизвестного формата")
        if result["choices"][0].get("finish_reason") == "length":
            logger.warning("Incomplete forecast: token limit reached")
            return []
        return [content.strip()]

    @classmethod
    def _is_target_answer(cls, text: str) -> bool:
        sentences = cls._sentences(text)
        if len(sentences) != 4:
            return False
        if len({s.casefold() for s in sentences}) != 4:
            return False
        for sentence in sentences:
            if not re.fullmatch(
                r"(?:Вы|Вам|Вас|Ваш|Ваша|Ваше|Ваши)"
                r"(?: [а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)?,?){7,11}\.", sentence
            ):
                return False
            if sentence.endswith(",.") or re.search(
                r"\b(?:гороскоп|прогноз|предложени[еяй]|инструкци[яию]|"
                r"нейросеть|языковая модель|после этого|затем)\b", sentence, re.I
            ):
                return False
        return True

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
        return " ".join(complete[:4])

    @classmethod
    def _format_body(cls, text: str) -> str:
        sentences = cls._sentences(text)[:4]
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
        lowered = text.lower()
        direct_count = len(re.findall(
            r"\b(?:вы|вам|вас|ваш|ваша|ваше|ваши|вашего|вашему|вашим)\b",
            lowered,
        ))
        agreement_errors = len(re.findall(r"\bвы\b[^.!?]{0,60}\b\w+(?:ются|ятся)\b", lowered))
        score = 12 + min(direct_count, 4) - agreement_errors * 10 - abs(4 - len(sentences)) * 2 - repeated * 0.15
        if len(set(words)) / len(words) < 0.55:
            score -= 4
        if re.search(r"[a-z]", lowered):
            score -= 12
        if any(marker in lowered for marker in (
            "родился", "окончил", "институт", "биография", "список литературы",
            "я был", "я вышел", "я решил",
        )):
            score -= 8
        return score
