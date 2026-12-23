"""Digest-only observations of checkpoint and compaction boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from kleene.hashing import canonical_json_sha256


def _digest(value: object) -> None:
    if not isinstance(value, str) or len(value) != 64 or not all(c in "0123456789abcdef" for c in value):
        raise ValueError("Invalid boundary digest")


def _hashes(values: Iterable[Any] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes, dict)):
        raise ValueError("Expected an ordered sequence")
    return tuple(canonical_json_sha256(v) for v in values)


def _series(values) -> None:
    if values is not None:
        if not isinstance(values, tuple):
            raise ValueError("Invalid digest series")
        for v in values:
            _digest(v)


def decode(cls, data: dict, series: tuple[str, ...]):
    parsed = dict(data)
    for k in series:
        if k in parsed and parsed[k] is not None:
            if not isinstance(parsed[k], list):
                raise ValueError("Expected array of digests")
            parsed[k] = tuple(parsed[k])
    return cls(**parsed)


def _key(key: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Expected a stable, nonempty key")
    return canonical_json_sha256(key)


@dataclass(frozen=True)
class Checkpoint:
    """The same logical snapshot on write and on restore, before user input or new work."""

    phase: str
    stream: str
    checkpoint_id: str
    messages: tuple[str, ...] | None
    pending: tuple[str, ...] | None
    requested_id: str | None = None

    def __post_init__(self):
        if self.phase not in ("save", "load", "rejected"):
            raise ValueError("Unsupported checkpoint event")
        _digest(self.stream)
        _digest(self.checkpoint_id)
        _series(self.messages)
        _series(self.pending)
        if self.requested_id is not None:
            _digest(self.requested_id)

    @classmethod
    def capture(
        cls,
        phase: str,
        *,
        stream: str,
        checkpoint_id: str,
        messages: Iterable[Any] | None,
        pending: Iterable[Any] | None = None,
        requested_id: str | None = None,
    ) -> Checkpoint:
        return cls(
            phase,
            _key(stream),
            _key(checkpoint_id),
            _hashes(messages),
            _hashes(pending),
            _key(requested_id) if requested_id is not None else None,
        )

    def redacted(self, digest):
        return replace(
            self,
            stream=digest(self.stream),
            checkpoint_id=digest(self.checkpoint_id),
            requested_id=digest(self.requested_id),
            messages=_map(self.messages, digest),
            pending=_map(self.pending, digest),
        )


@dataclass(frozen=True)
class Effect:
    """One durable commit receipt for an explicitly once-only application operation."""

    stream: str
    operation: str
    receipt: str

    def __post_init__(self):
        for value in (self.stream, self.operation, self.receipt):
            _digest(value)

    @classmethod
    def capture(cls, operation: str, receipt: str, *, stream: str) -> Effect:
        return cls(_key(stream), _key(operation), _key(receipt))

    def redacted(self, digest):
        return Effect(digest(self.stream), digest(self.operation), digest(self.receipt))


def _map(series, digest):
    return tuple(map(digest, series)) if series is not None else None


@dataclass(frozen=True)
class StateWindow:
    """Two state snapshots around a possible, asynchronously notified compaction."""

    before: tuple[str, ...]
    kept: tuple[str, ...]
    stored: str
    request_index: int

    def __post_init__(self):
        if self.before is None or self.kept is None or type(self.request_index) is not int or self.request_index < 1:
            raise ValueError("Invalid state window")
        _series(self.before)
        _series(self.kept)
        _digest(self.stored)

    def redacted(self, digest):
        return StateWindow(_map(self.before, digest), _map(self.kept, digest), digest(self.stored), self.request_index)


@dataclass(frozen=True)
class Compaction:
    """Partition at one state transition. Digest the stored summary, never the rendered prompt."""

    before: tuple[str, ...] | None
    sources: tuple[str, ...]
    kept: tuple[str, ...] | None
    summary: str
    stored: str | None
    source_count: int
    kept_count: int
    required: tuple[str, ...] = ()
    summary_inputs: tuple[str, ...] | None = None
    request_index: int | None = None
    preserve_order: bool = False

    def __post_init__(self):
        for value in (self.source_count, self.kept_count):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid message count")
        if type(self.preserve_order) is not bool:
            raise ValueError("Invalid ordering policy")
        if self.request_index is not None and (type(self.request_index) is not int or self.request_index < 1):
            raise ValueError("Invalid request index")
        if self.sources is None or self.required is None:
            raise ValueError("Missing compaction source list")
        for series in (self.before, self.sources, self.kept, self.required, self.summary_inputs):
            _series(series)
        _digest(self.summary)
        if self.stored is not None:
            _digest(self.stored)

    @classmethod
    def capture(
        cls,
        *,
        before: Iterable[Any] | None,
        sources: Iterable[Any],
        kept: Iterable[Any] | None,
        summary: Any,
        stored: Any | None,
        source_count: int | None = None,
        kept_count: int | None = None,
        required: Iterable[Any] = (),
        summary_inputs: Iterable[Any] | None = None,
        request_index: int | None = None,
        preserve_order: bool = False,
    ) -> Compaction:
        selected = _hashes(sources)
        retained = _hashes(kept)
        if selected is None or summary is None:
            raise ValueError("Expected a declared selection and its output")
        return cls(
            _hashes(before),
            selected,
            retained,
            canonical_json_sha256(summary),
            canonical_json_sha256(stored) if stored is not None else None,
            len(selected) if source_count is None else source_count,
            len(retained or ()) if kept_count is None else kept_count,
            _hashes(required),
            _hashes(summary_inputs),
            request_index,
            preserve_order,
        )

    def redacted(self, digest):
        return replace(
            self,
            before=_map(self.before, digest),
            sources=_map(self.sources, digest),
            kept=_map(self.kept, digest),
            summary=digest(self.summary),
            stored=digest(self.stored),
            required=_map(self.required, digest),
            summary_inputs=_map(self.summary_inputs, digest),
        )
