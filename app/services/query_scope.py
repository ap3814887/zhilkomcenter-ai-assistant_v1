import re

from app.services.kb_memory import normalize_question


def scope_clarification(message: str) -> str | None:
    value = normalize_question(message)
    if "телефон" in value and re.search(r"\b(президент\w*|банк\w*|администрац\w*)\b", value):
        return "В этой базе нет подтверждённого телефона указанной организации или должностного лица. Уточните вопрос о Жилкомцентре."
    if re.search(r"\b(авари\w*|диспетчер\w*)\b", value):
        return ("В базе нет подтверждённого телефона аварийно-диспетчерской службы. "
                "Уточните вашу управляющую или ресурсоснабжающую организацию. "
                "Телефон информационной службы Жилкомцентра не заменяет аварийную службу.")
    if re.search(r"\b(друг\w* город\w*|чуж\w* поставщик\w*|друг\w* поставщик\w*|москв\w*|санкт петербург\w*)\b", value):
        return ("Эта справка относится к ООО «Жилкомцентр» в Новокузнецке. "
                "Для другого города или поставщика нужны его официальные сведения.")
    if re.search(r"\b(передай|отправь|оплати|заплати|отмени|удали|прими|примите)\b", value):
        return ("Я могу объяснить порядок действий, но не отправляю показания, "
                "не провожу платежи и не изменяю лицевые счета. "
                "Уточните, для какого действия нужна инструкция.")
    return None


def needs_clarification(message: str, candidate_question: str, candidate_answer: str) -> bool:
    query = normalize_question(message)
    evidence = normalize_question(candidate_question + " " + candidate_answer)
    # Не игнорируем ограничение, отсутствующее в найденном материале.
    for marker in ("без комиссии", "только по телефону", "не через сайт", "без интернета"):
        if marker in query and marker not in evidence:
            return True
    return False


def asks_where_to_send(message: str) -> bool:
    """Вопрос о способе отправки без указания предмета обращения."""
    return re.fullmatch(
        r"(?:куда|как) (?:мне )?(?:(?:можно|нужно|лучше) )?"
        r"(?:отправить|направить|передать|подать)(?: это| их)?",
        normalize_question(message),
    ) is not None
