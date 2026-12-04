"""Conversation history and context-window management.

History is stored as *units*: a unit starts with a user message and owns every assistant and
tool message that followed it. Trimming and summarisation operate on whole units, so an
assistant message containing ``tool_calls`` is never separated from its ``tool`` results
(the Chat Completions API rejects such histories).

When the estimated prompt size exceeds the budget, the oldest units (beyond
``keep_recent_units``) are removed from the prompt and handed to a summariser that runs in the
background; the resulting summary is injected into the context block on later turns.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.llm import prompts

Message = dict[str, Any]
Summarizer = Callable[[str, list[Message]], Awaitable[str]]


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: ~3 chars/token for Arabic-heavy text, ~4 for English."""
    if not text:
        return 0
    arabic = sum(1 for ch in text if "؀" <= ch <= "ۿ")
    ratio = 2.5 if arabic > len(text) / 3 else 3.8
    return int(len(text) / ratio) + 4


def _message_tokens(msg: Message) -> int:
    total = estimate_tokens(str(msg.get("content") or ""))
    if msg.get("tool_calls"):
        total += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


@dataclass
class _Unit:
    messages: list[Message] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(_message_tokens(m) for m in self.messages)


class ConversationContext:
    def __init__(self, company: str, token_budget: int, keep_recent_units: int) -> None:
        self._system = prompts.system_prompt(company)
        self._budget = token_budget
        self._keep = keep_recent_units
        self._units: list[_Unit] = []
        self._preamble: list[Message] = []  # assistant greeting before the first user turn
        self.summary = ""
        self.language = "ar-EG"
        self.identified = False
        self.identity = "not checked"  # identity line shown to the model (set by the session)
        self.customer_name = ""
        self.memory_text = ""
        self.tickets_text = ""
        self.facts_text = ""
        self.mood_text = "neutral"  # from the sentiment tracker, refreshed every caller turn

    # ----------------------------------------------------------------- mutation

    def add_user(self, text: str) -> None:
        self._units.append(_Unit([{"role": "user", "content": text}]))

    def replace_last_user(self, text: str) -> None:
        """Merge a continuation into the last unanswered user message."""
        if self._units and self._units[-1].messages[0]["role"] == "user" and len(self._units[-1].messages) == 1:
            self._units[-1].messages[0]["content"] = text
        else:
            self.add_user(text)

    def correct_last_user(self, old: str, new: str) -> bool:
        """Replace the text of the current turn's user message (a promoted speculation whose final
        transcript differs slightly from the partial it was generated from)."""
        if self._units and self._units[-1].messages[0]["role"] == "user":
            msg = self._units[-1].messages[0]
            if msg["content"] == old:
                msg["content"] = new
                return True
        return False

    def remove_last_user(self, text: str) -> bool:
        """Undo a provisional (speculative) user message if it is still the unanswered last unit."""
        if (
            self._units
            and self._units[-1].messages[0]["role"] == "user"
            and self._units[-1].messages[0]["content"] == text
        ):
            self._units.pop()
            return True
        return False

    def last_user_text(self) -> str | None:
        """Content of the most recent user message (the turn currently being answered)."""
        if self._units and self._units[-1].messages[0]["role"] == "user":
            return str(self._units[-1].messages[0]["content"] or "") or None
        return None

    def previous_turn_tool_results(self, tool_name: str) -> list[str]:
        """Results of ``tool_name`` calls made while answering the caller's PREVIOUS message."""
        if len(self._units) < 2:
            return []
        messages = self._units[-2].messages
        ids = {
            str(call.get("id"))
            for m in messages
            if m.get("role") == "assistant"
            for call in (m.get("tool_calls") or [])
            if (call.get("function") or {}).get("name") == tool_name
        }
        return [
            str(m.get("content") or "") for m in messages if m.get("role") == "tool" and m.get("tool_call_id") in ids
        ]

    def last_user_unanswered(self) -> str | None:
        if self._units and len(self._units[-1].messages) == 1:
            content = self._units[-1].messages[0]["content"]
            return str(content)
        return None

    def add_assistant(self, text: str, tool_calls: list[dict[str, Any]] | None = None) -> None:
        msg: Message = {"role": "assistant", "content": text or None}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if not self._units:
            self._preamble.append(msg)
        else:
            self._units[-1].messages.append(msg)

    def add_assistant_message(self, text: str, tool_calls: list[dict[str, Any]] | None = None) -> Message:
        """Like ``add_assistant`` but returns the stored message so it can be amended later
        (e.g. truncated to what the caller actually heard before interrupting)."""
        self.add_assistant(text, tool_calls)
        target = self._units[-1].messages if self._units else self._preamble
        return target[-1]

    def add_note(self, text: str) -> None:
        """System note inside the current unit (e.g. a tool result that completed after the
        caller interrupted, when the original tool_call already has a placeholder result)."""
        msg: Message = {"role": "system", "content": text}
        if not self._units:
            self._preamble.append(msg)
        else:
            self._units[-1].messages.append(msg)

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        msg: Message = {"role": "tool", "tool_call_id": tool_call_id, "content": content}
        if not self._units:
            self._preamble.append(msg)
        else:
            self._units[-1].messages.append(msg)

    # ----------------------------------------------------------------- prompt building

    def _context_message(self) -> Message:
        return {
            "role": "system",
            "content": prompts.context_block(
                self.language,
                self.identity,
                self.memory_text,
                self.tickets_text,
                self.facts_text,
                self.summary,
                mood=self.mood_text,
            ),
        }

    def build_messages(self) -> list[Message]:
        fixed = [{"role": "system", "content": self._system}, self._context_message()]
        budget = self._budget - sum(_message_tokens(m) for m in fixed)
        selected: list[_Unit] = []
        for unit in reversed(self._units):
            if budget - unit.tokens < 0 and selected:
                break
            budget -= unit.tokens
            selected.append(unit)
        selected.reverse()
        messages = list(fixed)
        if len(selected) == len(self._units):
            messages.extend(self._preamble)
        for unit in selected:
            messages.extend(unit.messages)
        return messages

    def units_to_summarize(self) -> list[Message]:
        """Pop units beyond the recent window when over budget; returns their messages."""
        total = sum(u.tokens for u in self._units)
        if total <= self._budget * 0.7 or len(self._units) <= self._keep:
            return []
        old, self._units = self._units[: -self._keep], self._units[-self._keep :]
        self._preamble = []
        return [m for u in old for m in u.messages]

    def merge_summary(self, new_summary: str) -> None:
        self.summary = f"{self.summary} {new_summary}".strip() if self.summary else new_summary

    def transcript_text(self, messages: list[Message] | None = None) -> str:
        source = messages if messages is not None else [m for u in self._units for m in u.messages]
        lines = []
        for m in source:
            if m["role"] in ("user", "assistant") and m.get("content"):
                lines.append(f"{m['role']}: {m['content']}")
            elif m["role"] == "tool":
                lines.append(f"tool_result: {str(m['content'])[:300]}")
        return "\n".join(lines)
