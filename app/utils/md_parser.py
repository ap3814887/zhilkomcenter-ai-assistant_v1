from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


# -----------------------------
# Формат базы знаний (новый)
# -----------------------------
# Ожидаем Markdown-файлы такого вида:
#
# ---
# category: ...
# title: ...
# ---
#
# ## QA
#
# ### Q: Вопрос?
# A: Ответ...
# (ответ может быть многострочным, включая списки/markdown)
#
# ### Q: Ещё вопрос?
# A: Ещё ответ...
#
# Мы парсим блоки "Q/A" и отдаём в ingest.
#
# Важно:
# - Мы НЕ пытаемся "переформулировать" ответ. Возвращаем ровно текст A: как в базе.
# - Markdown внутри ответа сохраняем (списки, жирный текст и т.д.).


@dataclass(frozen=True)
class QAItem:
    doc: str
    question: str
    answer: str


@dataclass(frozen=True)
class ChunkItem:
    doc: str
    chunk_id: int
    text: str
    question: str = ""

    @property
    def embedding_text(self):
        return f"{self.question}\n{self.text}" if self.question else self.text


_FRONTMATTER_RE = re.compile(r"(?s)\A---\s*\n.*?\n---\s*\n")


def _strip_frontmatter(md: str) -> str:
    '''Убираем YAML frontmatter (если есть).'''
    return _FRONTMATTER_RE.sub("", md, count=1)


_Q_RE = re.compile(r"(?m)^\s*###\s*Q:\s*(.+?)\s*$")
_A_RE = re.compile(r"(?m)^\s*A:\s*(.*)$")


def parse_md_to_qa(doc_name: str, md_text: str) -> List[QAItem]:
    '''Парсим Q/A из md в новом формате.

    Алгоритм:
    1) Убираем frontmatter.
    2) Ищем все строки "### Q: ..."
    3) Для каждого вопроса ищем ближайшую строку "A:" и берём
       весь текст до следующего вопроса или конца файла.
    '''
    md = _strip_frontmatter(md_text)

    q_matches = list(_Q_RE.finditer(md))
    if not q_matches:
        return []

    items: List[QAItem] = []

    for idx, qm in enumerate(q_matches):
        q_end = qm.end()
        q_text = qm.group(1).strip()

        # Границы блока: от конца строки с вопросом до следующего вопроса/EOF
        block_end = q_matches[idx + 1].start() if idx + 1 < len(q_matches) else len(md)
        block = md[q_end:block_end]

        # Ищем строку A: внутри блока
        am = _A_RE.search(block)
        if not am:
            # Вопрос без ответа - пропускаем (в проде лучше логировать)
            continue

        # am.group(1) - текст после "A:" в той же строке
        answer_first_line = am.group(1).rstrip()

        # Текст после строки A: (многострочный ответ)
        after_a = block[am.end():]

        # Собираем полный ответ: первая строка + остаток (сохранить форматирование)
        answer = (answer_first_line + "\n" + after_a).strip()

        # Чистим хвостовые пробелы на строках
        answer = "\n".join([ln.rstrip() for ln in answer.splitlines()]).strip()

        items.append(QAItem(doc=doc_name, question=q_text, answer=answer))

    return items


def parse_md_to_chunks(
    doc_name: str,
    md_text: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[ChunkItem]:
    """Разбивает ответы на выдержки, сохраняя вопрос для вычисления эмбеддинга."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Нужно 0 <= chunk_overlap < chunk_size")
    md = _strip_frontmatter(md_text)

    # Берём ответы из Q/A (самый "инструктивный" контент)
    qa_items = parse_md_to_qa(doc_name, md)
    answers = []
    for qa in qa_items:
        ans = qa.answer.strip()
        if ans:
            answers.append((qa.question, ans))

    # Если Q/A не найден, делаем fallback: чистим Markdown и чанкуем весь текст
    if not answers:
        cleaned = md
        cleaned = re.sub(r"(?m)^\s*##\s*QA\s*$", "", cleaned)
        cleaned = re.sub(r"(?m)^\s*###\s*Q:.*$", "", cleaned)
        cleaned = re.sub(r"(?m)^\s*A:\s*", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if not cleaned:
            return []
        answers = [("", cleaned)]

    chunks: List[ChunkItem] = []
    cid = 0

    for question, ans in answers:
        start = 0
        text_len = len(ans)

        while start < text_len:
            end = min(text_len, start + chunk_size)
            chunk_text = ans[start:end].strip()

            if chunk_text:
                chunks.append(ChunkItem(doc=doc_name, chunk_id=cid, text=chunk_text, question=question))
                cid += 1

            if end == text_len:
                break
            new_start = end - chunk_overlap
            if new_start <= start:
                new_start = end
            start = max(new_start, 0)

    return chunks
