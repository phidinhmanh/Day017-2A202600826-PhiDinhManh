from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


@dataclass
class BaselineAgent:
    """Agent A: within-session memory only, no persistent profile, no compact."""

    config: LabConfig | None = None
    force_offline: bool = False
    sessions: dict[str, SessionState] = field(default_factory=dict)
    langchain_agent: object | None = None

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = load_config()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        st = self.sessions.get(thread_id)
        return st.token_usage if st else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        st = self.sessions.get(thread_id)
        return st.prompt_tokens_processed if st else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        st = self.sessions.setdefault(thread_id, SessionState())
        st.messages.append({"role": "user", "content": message})
        reply = _deterministic_ack(message)
        st.messages.append({"role": "assistant", "content": reply})
        new_msg_tokens = estimate_tokens(message) + estimate_tokens(reply)
        st.token_usage += new_msg_tokens
        st.prompt_tokens_processed += sum(
            estimate_tokens(m["content"]) for m in st.messages
        )
        return {
            "reply": reply,
            "agent_tokens": new_msg_tokens,
            "prompt_tokens_processed": st.prompt_tokens_processed,
            "compactions": 0,
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        st = self.sessions.setdefault(thread_id, SessionState())
        st.messages.append({"role": "user", "content": message})
        system = (
            "Bạn là AI agent baseline: chỉ nhớ trong cùng thread, "
            "KHÔNG có User.md bền vững. Trả lời ngắn gọn, không cố nhớ "
            "thông tin người dùng qua thread mới."
        )
        recent = [
            {"role": m["role"], "content": m["content"]}
            for m in st.messages[-10:]
        ]
        messages = [{"role": "system", "content": system}, *recent]
        try:
            reply = self.langchain_agent.invoke(messages).content
        except Exception as exc:  # pragma: no cover
            reply = f"[live error: {exc}] " + _deterministic_ack(message)
        st.messages.append({"role": "assistant", "content": reply})
        new_msg_tokens = estimate_tokens(message) + estimate_tokens(reply)
        st.token_usage += new_msg_tokens
        st.prompt_tokens_processed += sum(
            estimate_tokens(m["content"]) for m in st.messages
        )
        return {
            "reply": reply,
            "agent_tokens": new_msg_tokens,
            "prompt_tokens_processed": st.prompt_tokens_processed,
            "compactions": 0,
        }

    def _maybe_build_langchain_agent(self) -> None:
        if self.langchain_agent is not None:
            return
        try:
            from model_provider import build_chat_model
            self.langchain_agent = build_chat_model(self.config.model)
        except Exception as exc:  # pragma: no cover
            self.langchain_agent = None
            print(f"[warn] baseline LangChain model not built: {exc}")


def _deterministic_ack(message: str) -> str:
    msg = message.strip()
    if not msg:
        return "Bạn muốn mình hỗ trợ gì?"
    return f"Baseline ghi nhận: {msg[:120]}"