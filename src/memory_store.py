from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


def estimate_tokens(text: str) -> int:
    """Heuristic token estimator: ~4 chars per token, stable for offline bench."""
    if not text:
        return 0
    return max(1, len(text) // 4)


# Vietnamese Unicode-safe character class.
# Covers uppercase with diacritics (Đ, À, Ố, Ủ...) which the range à-ỹ misses.
VN_CHAR = r"[A-Za-zÀ-ỸĐđ0-9_]"
VN_WORD = r"[A-Za-zÀ-ỸĐđ0-9_\s]+"
VN_HEAD = r"[A-ZÀ-ỸĐ][a-zà-ỹ]+"
VN_PHRASE = rf"{VN_HEAD}(?:\s+{VN_HEAD})*"

DEFAULT_PROFILE = """# User Profile

- **Name**: (unknown)
- **Location**: (unknown)
- **Profession**: (unknown)
- **Response Style**: (unknown)
- **Favorite Drink**: (unknown)
- **Favorite Food**: (unknown)
- **Pet**: (unknown)
- **Interests**: (unknown)
"""


def _slugify(user_id: str) -> str:
    safe = re.sub(r"[^a-z0-9_-]+", "-", (user_id or "").lower()).strip("-")
    return safe or "user"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` per user_id."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        return self.root_dir / f"{_slugify(user_id)}.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return DEFAULT_PROFILE
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        path = self.path_for(user_id)
        if not path.exists():
            return False
        text = path.read_text(encoding="utf-8")
        if search_text not in text:
            return False
        path.write_text(text.replace(search_text, replacement, 1), encoding="utf-8")
        return True

    def upsert_fact(self, user_id: str, key: str, value: str) -> Path:
        """Atomic replace: each key appears at most once in User.md.

        - If `- **<key>**: ...` line exists, replace its value in place.
        - Otherwise append a new bullet line at the end.
        """
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8") if path.exists() else DEFAULT_PROFILE
        pattern = re.compile(rf"^- \*\*{re.escape(key)}\*\*:.*$", re.MULTILINE)
        new_line = f"- **{key}**: {value}"
        if pattern.search(text):
            new_text = pattern.sub(new_line, text, count=1)
        else:
            separator = "" if text.endswith("\n") else "\n"
            new_text = text.rstrip() + separator + "\n" + new_line + "\n"
        path.write_text(new_text, encoding="utf-8")
        return path

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse `- **key**: value` bullets into a dict."""
        text = self.read_text(user_id)
        out: dict[str, str] = {}
        for m in re.finditer(r"^- \*\*(.+?)\*\*:\s*(.+?)\s*$", text, re.MULTILINE):
            out[m.group(1).strip()] = m.group(2).strip()
        return out