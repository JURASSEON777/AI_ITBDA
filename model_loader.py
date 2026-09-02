import torch, re, logging
from transformers import AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RuGPT3Generator:
    def __init__(
	self,
	model_name: str = "ai-forever/rugpt3small_based_on_gpt2"
    ):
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

    def generate(
	self,
	prompt: str,
	max_new_tokens: int = 280,
	temperature: float = 0.85,
	top_p: float = 0.92,
	top_k: int = 50
    ) -> str:
        """
        Генерация текста по промпту.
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

		    do_sample=True,
		    temperature=temperature,
		    top_p=top_p,
		    top_k=top_k,

                    repetition_penalty=1.15,  # лёгкий штраф за повторы
                    no_repeat_ngram_size=4,  # не повторяем длинные фразы

                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # Декодируем только новые токены (без промпта)
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            text = generated_text.strip()

	    text = self._clean_text(text)

	    return text or "Не удалось сгенерировать подходящий гороскоп

	except Exception as e:
		logger.error(f"Ошибка генерации: {e}", exc_info=True)
		return "Не удалось сгенерировать подходящий гороскоп"



    @staticmethod
    def _clean_text(text: str) -> str:
	text=text.strip()
	forbidden_headers=[
	    "Гороскоп:",
	    "Текст гороскопа:",
	    "Ответ:",
	    "Цели:",
	    "Герои:",
	    "План:",
	    "Выводы:",
	]

	for header in forbidden_headers:
	    if text.startswith(header):
		text = text[len(header):].strip()

	lines = []

	for line in text.splitlines():
	    line=line.strip()

	    if not line:
		continue

	    if line.startswith(("-", "*", ".")):
		line=line[1:].strip()

	    if line:
		lines.append(line)

	text="\n".join(lines).strip()

	paragraphs = [
	    para.strip()
	    for para in re.split(r"\n\s*\n", text)
	    in para.strip()
	]

	if len(paragraphs) >= 2:
	    return "\n\n".join(paragraphs[:2])

	sentences = re.split(
	    r"(?<=[.!?])\s+",
	    text
	)

	sentences = [
	    sentence.strip()
	    for sentence in sentences
	    if sentence.strip()
	]


	if len(sentences) >= 6:
	    middle = len(sentences) // 2

	    frst_para=" ".join(
		sentences[:middle]
	    )

	    scnd_para=" ".join(
		sentences[middle:]
	    )

	    return (
		frst_para + "\n\n" + scnd_para
	    )
	return text
