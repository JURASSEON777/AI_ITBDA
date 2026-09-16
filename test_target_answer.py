import unittest
from unittest.mock import Mock

from model_loader import RuGPT3Generator


GOOD = "\n".join([
    "Вы получите письмо от кота с приглашением на ужин.",
    "Вас удивит чайник с необычным талантом предсказывать завтрашнюю погоду.",
    "Вам подарят зонтик для прогулок под дождём из конфет.",
    "Вы найдёте в шкафу билет на концерт поющих облаков.",
])


class TargetAnswerTests(unittest.TestCase):
    def test_accepts_four_independent_sentences(self):
        self.assertTrue(RuGPT3Generator._is_target_answer(GOOD))

    def test_rejects_explanations_wrong_count_and_truncation(self):
        for value in ("Конечно!\n" + GOOD, GOOD.rsplit("\n", 1)[0],
                      GOOD + "\nВот такой прогноз.", GOOD[:-1],
                      GOOD.replace("письмо", "letter"),
                      "\n".join([GOOD.splitlines()[0]] * 4)):
            with self.subTest(value=value):
                self.assertFalse(RuGPT3Generator._is_target_answer(value))

    def test_retry_is_deterministic_and_only_valid_text_is_returned(self):
        generator = RuGPT3Generator.__new__(RuGPT3Generator)
        generator._sample_candidates = Mock(side_effect=[["Пояснение."], [GOOD]])
        answer = generator.generate("Знак: Весы. Дата: 09.09.2026")
        self.assertTrue(answer.startswith(
            "Вот гороскоп на 09.09.2026 для знака зодиака Весы\n\n"))
        calls = generator._sample_candidates.call_args_list
        self.assertEqual(calls[1].kwargs["seed"], calls[0].kwargs["seed"] + 1)
        self.assertNotIn("Пояснение", answer)

    def test_exhausted_attempts_never_return_invalid_text(self):
        generator = RuGPT3Generator.__new__(RuGPT3Generator)
        generator._sample_candidates = Mock(return_value=["Неполный ответ."])
        with self.assertRaises(RuntimeError):
            generator.generate("Знак: Весы. Дата: 09.09.2026")
        self.assertEqual(generator._sample_candidates.call_count, 2)

    def test_token_truncation_is_rejected_even_with_four_sentences(self):
        generator = RuGPT3Generator.__new__(RuGPT3Generator)
        generator.model = Mock()
        generator.model.create_chat_completion.return_value = {
            "choices": [{"finish_reason": "length", "message": {"content": GOOD}}]
        }
        self.assertEqual(generator._sample_candidates([], 300, .68, .88, 35, 1), [])


if __name__ == "__main__":
    unittest.main()
