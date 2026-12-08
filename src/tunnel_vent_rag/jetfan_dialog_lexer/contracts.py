"""Data contracts for multi-turn tunnel ventilation dialog lexing and offset tracking."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class StrippedArtifact:
    """Record of a stripped invisible, BOM, or pictograph artifact from raw operator text."""

    kind: str
    raw_char: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "codepoint": f"U+{ord(self.raw_char):04X}" if len(self.raw_char) == 1 else "MULTI",
            "char_span": [self.char_start, self.char_end],
            "byte_span": [self.byte_start, self.byte_end],
        }


@dataclass(frozen=True)
class OffsetToken:
    """Normalized lexical token anchored to exact raw character and UTF-8 byte spans."""

    norm_text: str
    kind: str
    raw_slice: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "norm_text": self.norm_text,
            "kind": self.kind,
            "raw_slice": self.raw_slice,
            "char_span": [self.char_start, self.char_end],
            "byte_span": [self.byte_start, self.byte_end],
        }


@dataclass
class DialogContext:
    """Carry-over state across multi-turn tunnel control-room follow-up queries."""

    active_bore: Optional[str] = None
    active_section: Optional[str] = None
    active_hazard: Optional[str] = None
    active_fan_ids: Tuple[str, ...] = ()
    active_cross_passages: Tuple[str, ...] = ()
    active_mileages: Tuple[str, ...] = ()
    turn_count: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "active_bore": self.active_bore,
            "active_section": self.active_section,
            "active_hazard": self.active_hazard,
            "active_fan_ids": list(self.active_fan_ids),
            "active_cross_passages": list(self.active_cross_passages),
            "active_mileages": list(self.active_mileages),
            "turn_count": self.turn_count,
        }


@dataclass(frozen=True)
class LexedDialogTurn:
    """Structured output of cleaning, offset alignment, and coreference resolution."""

    turn_index: int
    raw_text: str
    cleaned_text: str
    tokens: Tuple[OffsetToken, ...]
    stripped_artifacts: Tuple[StrippedArtifact, ...]
    resolved_bore: Optional[str]
    resolved_section: Optional[str]
    resolved_hazard: Optional[str]
    resolved_fan_ids: Tuple[str, ...]
    resolved_cross_passages: Tuple[str, ...]
    resolved_mileages: Tuple[str, ...]
    coreference_applied: bool
    search_terms: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "turn_index": self.turn_index,
            "raw_text": self.raw_text,
            "cleaned_text": self.cleaned_text,
            "tokens": [t.to_dict() for t in self.tokens],
            "stripped_artifacts": [a.to_dict() for a in self.stripped_artifacts],
            "resolved_bore": self.resolved_bore,
            "resolved_section": self.resolved_section,
            "resolved_hazard": self.resolved_hazard,
            "resolved_fan_ids": list(self.resolved_fan_ids),
            "resolved_cross_passages": list(self.resolved_cross_passages),
            "resolved_mileages": list(self.resolved_mileages),
            "coreference_applied": self.coreference_applied,
            "search_terms": list(self.search_terms),
        }
