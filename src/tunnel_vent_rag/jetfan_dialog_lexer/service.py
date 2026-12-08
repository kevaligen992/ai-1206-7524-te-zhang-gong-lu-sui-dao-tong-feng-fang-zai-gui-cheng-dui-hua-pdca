"""Multi-turn tunnel ventilation dialog lexer with exact char/UTF-8 byte span mapping."""

import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import (
    DialogContext,
    LexedDialogTurn,
    OffsetToken,
    StrippedArtifact,
)

ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\ufe0e", "\ufe0f"})

_PATTERN_DOMAIN_ENTITY = re.compile(
    r"(?:(?:SEC-[NS]\d+|SHAFT-V\d+|(?:JF|AX)-[A-Z]?\d+|XC-\d+)|"
    r"(?:[YZ]?K\d+\+\d+(?:\.\d+)?)|"
    r"(?:\d+(?:\.\d+)?(?:m/s|ppm|Pa|MW|%))|"
    r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]+)",
    re.IGNORECASE,
)

_MILEAGE_RE = re.compile(r"^(?:[YZ])?K(\d+)\+(\d+)(?:\.\d+)?$", re.IGNORECASE)
_FAN_RE = re.compile(r"^(?:JF-[NS]\d+|AX-V\d+)$", re.IGNORECASE)
_XC_RE = re.compile(r"^XC-\d+$", re.IGNORECASE)
_SEC_RE = re.compile(r"^(?:SEC-[NS]\d+|SHAFT-V\d+)$", re.IGNORECASE)

_ANAPHORA_MARKERS = (
    "那台", "该风机", "上游风机", "下游风机", "反吹", "直接反吹",
    "如果", "扩到", "蔓延", "横通道呢", "呢", "怎么调整", "加开",
)


def _is_pictograph(ch: str) -> bool:
    cp = ord(ch)
    if (
        0x1F300 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or 0x1F000 <= cp <= 0x1F2FF
    ):
        return True
    return unicodedata.category(ch) == "So" and cp > 0x2500


def _build_utf8_byte_offsets(raw_text: str) -> List[int]:
    offsets = [0]
    for ch in raw_text:
        offsets.append(offsets[-1] + len(ch.encode("utf-8")))
    return offsets


def _normalize_with_spans(
    raw_text: str,
) -> Tuple[str, List[Tuple[int, int]], List[int], List[StrippedArtifact]]:
    byte_offsets = _build_utf8_byte_offsets(raw_text)
    norm_chars: List[str] = []
    norm_spans: List[Tuple[int, int]] = []
    artifacts: List[StrippedArtifact] = []

    idx = 0
    total = len(raw_text)
    while idx < total:
        ch = raw_text[idx]
        if ch == "\ufeff" and idx == 0:
            artifacts.append(
                StrippedArtifact("bom", ch, idx, idx + 1, byte_offsets[idx], byte_offsets[idx + 1])
            )
            idx += 1
            continue
        if ch in ZERO_WIDTH_CHARS:
            artifacts.append(
                StrippedArtifact("zero_width", ch, idx, idx + 1, byte_offsets[idx], byte_offsets[idx + 1])
            )
            idx += 1
            continue
        if _is_pictograph(ch):
            artifacts.append(
                StrippedArtifact("emoji", ch, idx, idx + 1, byte_offsets[idx], byte_offsets[idx + 1])
            )
            idx += 1
            continue

        cluster_start = idx
        idx += 1
        while idx < total and unicodedata.category(raw_text[idx]).startswith("M"):
            idx += 1
        cluster_end = idx
        cluster = raw_text[cluster_start:cluster_end]
        normalized = unicodedata.normalize("NFKC", cluster)
        if normalized == "\u3000":
            normalized = " "
        for nch in normalized:
            norm_chars.append(nch)
            norm_spans.append((cluster_start, cluster_end))

    return "".join(norm_chars), norm_spans, byte_offsets, artifacts


def _classify_token(text: str) -> str:
    upper = text.upper()
    if _FAN_RE.match(upper):
        return "fan_id"
    if _XC_RE.match(upper):
        return "cross_passage"
    if _SEC_RE.match(upper):
        return "section_id"
    if _MILEAGE_RE.match(upper):
        return "mileage"
    if re.fullmatch(r"[A-Za-z0-9_+-]+", text):
        return "alnum"
    return "cjk"


def _mileage_to_meters(token: str) -> Optional[int]:
    m = _MILEAGE_RE.match(token.upper())
    if not m:
        return None
    return int(m.group(1)) * 1000 + int(m.group(2))


def _infer_section_from_mileage(meters: int, bore: Optional[str]) -> str:
    prefix = "SEC-S" if bore == "right_bore" else "SEC-N"
    if meters < 12500:
        return f"{prefix}1"
    if meters < 15000:
        return f"{prefix}2"
    return f"{prefix}3"


def _extract_cjk_terms(segment: str) -> List[str]:
    keywords = (
        "射流风机", "轴流排烟风机", "排烟风机", "横通道", "人行横通道", "车行横通道",
        "正压送风", "正压风幕", "火灾", "起火", "冒烟", "烟雾", "烟气", "控烟",
        "排烟竖井", "竖井", "高压变电所", "倒闸", "一氧化碳", "能见度", "正转",
        "反转", "反吹", "停机", "锁定", "稀释通风", "临界风速", "左线", "右线",
        "左洞", "右洞", "服务通道", "防火阀", "排烟风阀",
    )
    found: List[str] = []
    for kw in keywords:
        if kw in segment and kw not in found:
            found.append(kw)
    if len(segment) >= 2:
        for i in range(len(segment) - 1):
            bg = segment[i : i + 2]
            if bg not in found:
                found.append(bg)
    return found


class JetfanDialogLexerService:
    """Stateless-per-call lexer supporting multi-turn tunnel ventilation context resolution."""

    def lex_turn(
        self,
        raw_text: str,
        context: Optional[DialogContext] = None,
        turn_index: int = 0,
    ) -> Tuple[LexedDialogTurn, DialogContext]:
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Operator utterance must be a non-empty string.")
        ctx = context if context is not None else DialogContext()

        cleaned_raw_norm, norm_spans, byte_offsets, artifacts = _normalize_with_spans(raw_text)
        collapsed_text = re.sub(r"\s+", " ", cleaned_raw_norm).strip()
        if not collapsed_text:
            raise ValueError("Operator utterance contains no usable content after cleaning.")

        tokens: List[OffsetToken] = []
        for match in _PATTERN_DOMAIN_ENTITY.finditer(cleaned_raw_norm):
            ns, ne = match.span()
            if ns >= len(norm_spans) or ne == 0:
                continue
            cs = norm_spans[ns][0]
            ce = norm_spans[ne - 1][1]
            bs = byte_offsets[cs]
            be = byte_offsets[ce]
            norm_tok = match.group(0)
            tok_kind = _classify_token(norm_tok)
            if tok_kind in {"fan_id", "cross_passage", "section_id", "mileage"}:
                norm_tok = norm_tok.upper()
            tokens.append(
                OffsetToken(
                    norm_text=norm_tok,
                    kind=tok_kind,
                    raw_slice=raw_text[cs:ce],
                    char_start=cs,
                    char_end=ce,
                    byte_start=bs,
                    byte_end=be,
                )
            )

        bore = self._detect_bore(collapsed_text)
        hazard = self._detect_hazard(collapsed_text)
        fan_ids = tuple(dict.fromkeys(t.norm_text for t in tokens if t.kind == "fan_id"))
        cross_passages = tuple(dict.fromkeys(t.norm_text for t in tokens if t.kind == "cross_passage"))
        mileages = tuple(dict.fromkeys(t.norm_text for t in tokens if t.kind == "mileage"))
        explicit_sections = [t.norm_text for t in tokens if t.kind == "section_id"]

        section: Optional[str] = explicit_sections[0] if explicit_sections else None
        if section is None and bore == "exhaust_shaft":
            section = "SHAFT-V1"
        if section is None and mileages:
            meters = _mileage_to_meters(mileages[0])
            if meters is not None:
                section = _infer_section_from_mileage(meters, bore or ctx.active_bore)

        coref_applied = False
        has_anaphora = any(marker in collapsed_text for marker in _ANAPHORA_MARKERS)
        if ctx.turn_count > 0:
            if bore is None and ctx.active_bore is not None:
                bore = ctx.active_bore
                coref_applied = True
            if section is None and ctx.active_section is not None:
                section = ctx.active_section
                coref_applied = True
            if hazard is None and ctx.active_hazard is not None:
                hazard = ctx.active_hazard
                coref_applied = True
            if not fan_ids and ctx.active_fan_ids and (has_anaphora or cross_passages):
                fan_ids = ctx.active_fan_ids
                coref_applied = True
            if not mileages and ctx.active_mileages:
                mileages = ctx.active_mileages
                coref_applied = True
            if not cross_passages and ctx.active_cross_passages and has_anaphora:
                cross_passages = ctx.active_cross_passages
                coref_applied = True

        # Infer bore from section or fan prefix if still unset
        if bore is None:
            if section and section.startswith("SHAFT"):
                bore = "exhaust_shaft"
            elif section and section.startswith("SEC-S"):
                bore = "right_bore"
            elif section and section.startswith("SEC-N"):
                bore = "left_bore"
            elif fan_ids and fan_ids[0].startswith("JF-S"):
                bore = "right_bore"
            elif fan_ids and fan_ids[0].startswith("JF-N"):
                bore = "left_bore"
            elif fan_ids and fan_ids[0].startswith("AX-"):
                bore = "exhaust_shaft"

        search_terms = self._build_search_terms(
            tokens, collapsed_text, bore, section, hazard, fan_ids, cross_passages
        )

        next_ctx = DialogContext(
            active_bore=bore,
            active_section=section,
            active_hazard=hazard,
            active_fan_ids=fan_ids,
            active_cross_passages=cross_passages,
            active_mileages=mileages,
            turn_count=ctx.turn_count + 1,
        )

        lexed = LexedDialogTurn(
            turn_index=turn_index,
            raw_text=raw_text,
            cleaned_text=collapsed_text,
            tokens=tuple(tokens),
            stripped_artifacts=tuple(artifacts),
            resolved_bore=bore,
            resolved_section=section,
            resolved_hazard=hazard,
            resolved_fan_ids=fan_ids,
            resolved_cross_passages=cross_passages,
            resolved_mileages=mileages,
            coreference_applied=coref_applied,
            search_terms=tuple(search_terms),
        )
        return lexed, next_ctx

    def lex_conversation(self, turns: Sequence[str]) -> List[LexedDialogTurn]:
        if not turns:
            raise ValueError("Conversation must contain at least one utterance.")
        ctx = DialogContext()
        results: List[LexedDialogTurn] = []
        for idx, utterance in enumerate(turns):
            lexed, ctx = self.lex_turn(utterance, context=ctx, turn_index=idx)
            results.append(lexed)
        return results

    @staticmethod
    def _detect_bore(text: str) -> Optional[str]:
        if "排烟竖井" in text or "竖井" in text or "AX-" in text.upper():
            return "exhaust_shaft"
        if "服务通道" in text:
            return "service_gallery"
        if "右线" in text or "右洞" in text or "SEC-S" in text.upper():
            return "right_bore"
        if "左线" in text or "左洞" in text or "SEC-N" in text.upper():
            return "left_bore"
        if "横通道" in text and "扩到" not in text and "蔓延" not in text:
            return "cross_passage"
        return None

    @staticmethod
    def _detect_hazard(text: str) -> Optional[str]:
        if any(w in text for w in ("起火", "火灾", "冒烟", "烟雾", "烟气", "控烟", "排烟", "火情", "反吹")):
            return "fire_smoke"
        if any(w in text for w in ("一氧化碳", "CO", "co", "ppm")):
            return "co_exceed"
        if any(w in text for w in ("能见度", "VI")):
            return "visibility_drop"
        if any(w in text for w in ("停电", "倒闸", "失电", "变电所")):
            return "power_cut"
        return None

    @staticmethod
    def _build_search_terms(
        tokens: Sequence[OffsetToken],
        cleaned_text: str,
        bore: Optional[str],
        section: Optional[str],
        hazard: Optional[str],
        fan_ids: Tuple[str, ...],
        cross_passages: Tuple[str, ...],
    ) -> List[str]:
        terms: List[str] = []
        for tok in tokens:
            if tok.kind == "cjk":
                for term in _extract_cjk_terms(tok.norm_text):
                    if term not in terms:
                        terms.append(term)
            else:
                if tok.norm_text not in terms:
                    terms.append(tok.norm_text)
        for extra in (bore, section, hazard, *fan_ids, *cross_passages):
            if extra and extra not in terms:
                terms.append(extra)
        if "左线" in cleaned_text and "左线" not in terms:
            terms.append("左线")
        if "右线" in cleaned_text and "右线" not in terms:
            terms.append("右线")
        return terms
