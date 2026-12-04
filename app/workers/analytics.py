"""Deterministic per-call analytics computed from the redacted transcript and session metadata."""

from __future__ import annotations

from typing import Any

from app.intelligence.sentiment import SentimentTracker


def compute_call_analytics(segments: list[dict[str, Any]], metadata: dict[str, Any] | None) -> dict[str, Any]:
    user = [s for s in segments if s.get("role") == "user"]
    assistant = [s for s in segments if s.get("role") == "assistant"]
    tracker = SentimentTracker()
    trajectory: list[float] = []
    for seg in user:
        tracker.observe_utterance(str(seg.get("text", "")))
        trajectory.append(round(tracker.frustration, 2))
    user_chars = sum(len(str(s.get("text", ""))) for s in user)
    agent_chars = sum(len(str(s.get("text", ""))) for s in assistant)
    stats = (metadata or {}).get("stats", {})
    return {
        "user_turns": len(user),
        "agent_turns": len(assistant),
        "interrupted_agent_turns": sum(1 for s in assistant if s.get("interrupted")),
        "barge_ins": stats.get("barge_ins"),
        "agent_talk_share": round(agent_chars / (agent_chars + user_chars), 3) if agent_chars + user_chars else None,
        "frustration_trajectory": trajectory,
        "final_frustration": trajectory[-1] if trajectory else 0.0,
        "languages": sorted({str(s.get("language")) for s in segments if s.get("language")}),
        "incomplete_user_turns": sum(1 for s in user if s.get("incomplete")),
        "llm_usage": stats.get("usage"),
        "end_reason": (metadata or {}).get("end_reason"),
    }
