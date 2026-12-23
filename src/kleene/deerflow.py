"""Opt-in, single-turn client entry points. The optional adapter owns host integration."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any


def _adapter():
    try:
        from deerflow_extension_kleene import embedded
    except ImportError as exc:
        raise RuntimeError(
            "Use the DeerFlow backend's Python environment with kleene and deerflow-extension-kleene 0.2 installed."
        ) from exc
    return embedded


def chat_once(message: str, *, thread_id: str | None = None, **client_options: Any) -> str:
    """Run one observed turn on a fresh DeerFlowClient and return the host's answer."""
    return _adapter().chat_once(message, thread_id=thread_id, **client_options)


def stream_once(message: str, *, thread_id: str | None = None, **client_options: Any) -> Generator[Any, None, None]:
    """Stream original host events. Exhaust the generator or close it on early exit."""
    return _adapter().stream_once(message, thread_id=thread_id, **client_options)
