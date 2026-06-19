"""Profile extraction + negation filter + compact summarization."""
from __future__ import annotations

import re

from memory_store import VN_CHAR, VN_HEAD, VN_PHRASE, VN_WORD


# Split messages into clauses for negation scoping.
_CLAUSE_SPLIT = re.compile(r"(?:[.!?]\s+|\s+nhưng\s+|\s+chứ\s+|\s+,\s+)", re.UNICODE)

_NEGATION_MARKERS = (
    "không còn", "chứ không phải", "chưa phải", "đừng nói", "đừng lấy",
    "đừng nhắc", "thông tin cũ", "đã cập nhật",
)
_TRANSIENT_MARKERS = (
    "vừa bay ra", "từng ở", "trước đó có nhắc",
)
_JOKE_MARKERS = (
    "chỉ là câu đùa", "đùa thôi", "đùa với", "hình như", "có lẽ", "hay là",
)
_DROP_MARKERS = _NEGATION_MARKERS + _TRANSIENT_MARKERS + _JOKE_MARKERS

_CORRECTION_TRIGGERS = (
    "đính chính", "không còn", "giờ là", "chứ không phải", "đã cập nhật",
)


def _split_clauses(message: str) -> list[str]:
    parts = _CLAUSE_SPLIT.split(message or "")
    return [p.strip() for p in parts if p.strip()]


def _has_drop_marker_around(clauses: list[str], idx: int, entity: str) -> bool:
    """Look ±1 clause for drop markers mentioning the entity."""
    needles = [entity.lower()]
    span = clauses[max(0, idx - 1): idx + 2]
    for clause in span:
        cl = clause.lower()
        if any(m in cl for m in _DROP_MARKERS):
            for needle in needles:
                if needle in cl:
                    return True
    return False


def _is_correction(message: str) -> bool:
    m = (message or "").lower()
    return any(t in m for t in _CORRECTION_TRIGGERS)


# === Per-fact extractors ================================================
def _extract_name(clauses: list[str]) -> str | None:
    pat = re.compile(
        r"(?:tên là|mình tên là|tên mình là)\s+"
        r"([A-Za-zÀ-ỸĐđ0-9_]+(?:\s+[A-Za-zÀ-ỸĐđ0-9_]+)*)",
        re.UNICODE | re.IGNORECASE,
    )
    for idx, c in enumerate(clauses):
        m = pat.search(c)
        if m and not _has_drop_marker_around(clauses, idx, m.group(1)):
            return m.group(1).strip()
    return None


_LOCATION_STOPWORDS = {
    "hiện tại", "đây", "đó", "kia", "này", "trên", "dưới", "trong",
    "xong", "xong", "được", "đấy",
}


def _extract_location(clauses: list[str]) -> str | None:
    pat = re.compile(
        rf"(?:ở\s+|sống tại\s+|nơi ở(?: hiện tại)? là\s+)({VN_HEAD}(?:\s+{VN_HEAD})?)",
        re.UNICODE | re.IGNORECASE,
    )
    candidates: list[tuple[int, str]] = []
    for idx, c in enumerate(clauses):
        for m in pat.finditer(c):
            val = m.group(1).strip()
            if val.lower() in _LOCATION_STOPWORDS:
                continue
            # Skip if second word is conjunction/leak
            parts = val.split()
            if len(parts) == 2 and parts[1].lower() in {"và", "đang", "là", "cũng", "để", "thì"}:
                val = parts[0]
            candidates.append((idx, val))
    # Prefer last non-dropped candidate (correction often comes last).
    for idx, val in reversed(candidates):
        if not _has_drop_marker_around(clauses, idx, val):
            return val
    return None


def _extract_profession(clauses: list[str], is_correction: bool) -> str | None:
    if is_correction:
        # Pattern: "không còn làm X nữa[,.] giờ (là|chuyển sang) Y"
        joined = " ".join(clauses)
        pat2 = re.compile(
            r"không còn làm\s+(.+?)\s*nữa.*?giờ\s+(?:là\s+|chuyển sang\s+)?"
            r"([A-Za-zÀ-ỸĐđ0-9_\s]+?engineer|[A-Za-zÀ-ỸĐđ0-9_\s]+?developer|"
            r"[A-Za-zÀ-ỸĐđ0-9_\s]+?manager|MLOps\s+\w+)",
            re.IGNORECASE | re.UNICODE | re.DOTALL,
        )
        m = pat2.search(joined)
        if m:
            return m.group(2).strip()
    pat = re.compile(
        r"(?:làm(?: công việc)?\s+|nghề\s+)"
        r"([A-Za-zÀ-ỸĐđ0-9_\s]+engineer|[A-Za-zÀ-ỸĐđ0-9_\s]+developer|"
        r"[A-Za-zÀ-ỸĐđ0-9_\s]+manager|MLOps\s+\w+)",
        re.IGNORECASE | re.UNICODE,
    )
    for idx, c in enumerate(clauses):
        m = pat.search(c)
        if m and not _has_drop_marker_around(clauses, idx, m.group(1)):
            return m.group(1).strip()
    return None


def _extract_style(clauses: list[str]) -> str | None:
    pat = re.compile(
        r"trả lời\s+((?:ngắn gọn|theo\s+\d+\s+bullet|có ví dụ[^.]*|có trade-off[^.]*|thành bullet[^.]*))",
        re.UNICODE | re.IGNORECASE,
    )
    for c in clauses:
        m = pat.search(c)
        if m:
            return m.group(1).strip()
    # Standalone cues
    style_keywords = (
        "ngắn gọn", "bullet ngắn", "3 bullet", "có ví dụ thực chiến",
        "có ví dụ thực tế", "có trade-off",
    )
    for c in clauses:
        for kw in style_keywords:
            if kw in c.lower():
                return kw
    return None


def _extract_drink(clauses: list[str]) -> str | None:
    pat = re.compile(
        r"đồ uống yêu thích là\s+([^,.]+?)(?:\.|,|$)",
        re.UNICODE | re.IGNORECASE,
    )
    for idx, c in enumerate(clauses):
        m = pat.search(c)
        if m:
            val = m.group(1).strip()
            if not _has_drop_marker_around(clauses, idx, val):
                return val
    return None


def _extract_food(clauses: list[str]) -> str | None:
    pat = re.compile(
        r"món ăn yêu thích là\s+([^,.]+?)(?:\.|,|$)",
        re.UNICODE | re.IGNORECASE,
    )
    for idx, c in enumerate(clauses):
        m = pat.search(c)
        if m:
            val = m.group(1).strip()
            if "uống" in val.lower():
                continue
            if not _has_drop_marker_around(clauses, idx, val):
                return val
    return None


def _extract_pet(clauses: list[str]) -> str | None:
    pat = re.compile(
        rf"nuôi(?:\s+một)?(?:\s+bé)?\s+(?:con\s+)?([a-zà-ỹ]+)(?:\s+tên(?:\s+là)?\s+({VN_CHAR}+))?",
        re.UNICODE | re.IGNORECASE,
    )
    for idx, c in enumerate(clauses):
        m = pat.search(c)
        if m:
            animal = m.group(1).strip()
            name = m.group(2)
            if animal.lower() in {"mình", "bạn", "bé", "một"}:
                continue
            if _has_drop_marker_around(clauses, idx, animal):
                continue
            if name:
                return f"{animal} tên {name.strip()}"
            return animal
    return None


def _extract_interests(clauses: list[str]) -> str | None:
    pat = re.compile(
        r"(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+)([^.]+)",
        re.UNICODE | re.IGNORECASE,
    )
    for c in clauses:
        m = pat.search(c)
        if m:
            val = m.group(1).strip()
            keywords = [k.strip() for k in re.split(r"[,và\s]+", val) if 2 <= len(k.strip()) <= 20]
            if keywords:
                return ", ".join(keywords[:6])
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts with negation filter."""
    if not message or not message.strip():
        return {}
    clauses = _split_clauses(message)
    if not clauses:
        return {}
    is_correction = _is_correction(message)

    # Pure question turns without assertion: skip
    if message.strip().endswith("?") and not is_correction and len(clauses) <= 1:
        return {}

    out: dict[str, str] = {}
    for key, extractor in (
        ("Name", _extract_name),
        ("Location", _extract_location),
        ("Profession", lambda cls: _extract_profession(cls, is_correction)),
        ("Response Style", _extract_style),
        ("Favorite Drink", _extract_drink),
        ("Favorite Food", _extract_food),
        ("Pet", _extract_pet),
        ("Interests", _extract_interests),
    ):
        val = extractor(clauses)
        if val and val.lower() not in {"(unknown)", "mình", "bạn"}:
            out[key] = val
    return out


# === Compact summarization ==============================================
_KEYWORD_TOPICS = (
    "Artemis III", "X-59", "WMO", "El Nino", "BC energy", "Power Smart",
    "Orion", "sonic boom", "MLOps", "Python", "RAG",
)
_NUMERIC = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|phần trăm|nghìn|triệu|feet|km|Mach)\b")
_MARKERS = ("correction", "đính chính", "preference", "phủ định", "correction,")


def _keywords_for(text: str) -> list[str]:
    found: list[str] = []
    low = text.lower()
    for topic in _KEYWORD_TOPICS:
        if topic.lower() in low:
            found.append(topic)
    found.extend(_NUMERIC.findall(text))
    for marker in _MARKERS:
        if marker in low:
            found.append(marker)
    return found


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Extract compact bullets from older messages (no full text)."""
    lines: list[str] = []
    start = max(0, len(messages) - max_items)
    for i, msg in enumerate(messages[start:], start=start):
        kws = _keywords_for(msg.get("content", ""))
        if not kws:
            continue
        role = msg.get("role", "?")[:1]
        lines.append(f"- [L{i}-{role}]: {', '.join(kws[:6])}")
    return "\n".join(lines)