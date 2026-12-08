"""Sentence-level citation grounding verifier and Helmholtz free-energy OOD gate."""

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .contracts import (
    GroundedSentence,
    GroundingEvidenceItem,
    GroundingReport,
    OodAssessment,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；!?])\s*|\n+")
_FAN_TOKEN_RE = re.compile(r"(?:JF-[NS]\d+|AX-V\d+)", re.IGNORECASE)
_SPEED_TOKEN_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*m/s", re.IGNORECASE)
_DOMAIN_ANCHOR_TOKENS = frozenset({
    "射流风机", "轴流", "排烟", "控烟", "风机", "横通道", "正压", "左线", "右线",
    "隧道", "火灾", "起火", "冒烟", "烟雾", "一氧化碳", "能见度", "竖井", "风阀",
    "反吹", "正转", "反转", "停机", "锁定", "风速", "变电所", "倒闸",
})


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute log(sum(exp(z / T))) using max-shift to avoid overflow/underflow."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive.")
    if not logits:
        raise ValueError("logits must be non-empty.")
    scaled = [float(z) / temperature for z in logits]
    max_val = max(scaled)
    acc = sum(math.exp(u - max_val) for u in scaled)
    return max_val + math.log(acc)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> Tuple[float, ...]:
    """Compute numerically stable softmax probabilities via max-shift."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive.")
    if not logits:
        return ()
    scaled = [float(z) / temperature for z in logits]
    max_val = max(scaled)
    exps = [math.exp(u - max_val) for u in scaled]
    denom = sum(exps)
    if denom <= 0.0:
        uniform = 1.0 / len(exps)
        return tuple(uniform for _ in exps)
    return tuple(e / denom for e in exps)


def compute_helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Helmholtz free energy F(z; T) = -T * LogSumExp(z / T)."""
    return -temperature * shifted_logsumexp(logits, temperature=temperature)


def _extract_bigrams(text: str) -> set[str]:
    tokens: set[str] = set()
    for m in re.finditer(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]+", text):
        seg = m.group(0)
        if re.fullmatch(r"[A-Za-z0-9_+-]+", seg):
            tokens.add(seg.upper())
        else:
            for i in range(max(1, len(seg) - 1)):
                tokens.add(seg[i : i + 2])
    return tokens


def split_checklist_sentences(draft_text: str) -> List[str]:
    raw_parts = _SENTENCE_SPLIT_RE.split(draft_text.strip())
    return [part.strip() for part in raw_parts if part and part.strip()]


class TunnelGroundCheckService:
    """Verifies disposal-checklist grounding and blocks OOD or unsupported claims."""

    def __init__(
        self,
        temperature: float = 1.25,
        energy_threshold: float = -1.15,
        min_domain_overlap: float = 0.08,
        min_sentence_overlap: float = 0.22,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self._temperature = temperature
        self._energy_threshold = energy_threshold
        self._min_domain_overlap = min_domain_overlap
        self._min_sentence_overlap = min_sentence_overlap

    def assess_ood(
        self,
        query_text: str,
        evidence_items: Sequence[GroundingEvidenceItem],
    ) -> OodAssessment:
        if not evidence_items:
            return OodAssessment(
                is_ood=True,
                free_energy=10.0,
                energy_threshold=self._energy_threshold,
                temperature=self._temperature,
                max_calibrated_prob=0.0,
                domain_overlap_ratio=0.0,
                reason_code="ABSTAIN_NO_CANDIDATE_EVIDENCE",
                logits_used=(),
            )

        q_tokens = _extract_bigrams(query_text)
        has_tunnel_anchor = any(anchor in query_text for anchor in _DOMAIN_ANCHOR_TOKENS) or bool(
            _FAN_TOKEN_RE.search(query_text)
            or re.search(r"(?:SEC-[NS]\d+|SHAFT-V\d+|XC-\d+|K\d+\+\d+)", query_text, re.IGNORECASE)
        )

        # Build calibrated relevance logits per retrieved clause
        logits: List[float] = []
        best_overlap = 0.0
        for item in evidence_items:
            ev_tokens = _extract_bigrams(f"{item.action_text} {' '.join(item.fan_ids)} {item.section_id}")
            overlap = len(q_tokens & ev_tokens) / max(1, len(q_tokens))
            best_overlap = max(best_overlap, overlap)
            # Combine sparse BM25 match strength and dense cosine similarity into energy logit
            logit = 0.55 * min(item.bm25_raw, 12.0) + 3.2 * max(-1.0, item.dense_raw) + 2.5 * overlap - 1.4
            logits.append(logit)

        free_energy = compute_helmholtz_free_energy(logits, temperature=self._temperature)
        probs = shifted_softmax(logits, temperature=self._temperature)
        max_prob = max(probs) if probs else 0.0

        is_ood = False
        reason = "IN_DISTRIBUTION"
        if not has_tunnel_anchor and best_overlap < self._min_domain_overlap:
            is_ood = True
            reason = "ABSTAIN_OOD_DOMAIN_MISMATCH"
        elif free_energy > self._energy_threshold:
            is_ood = True
            reason = "ABSTAIN_OOD_HIGH_FREE_ENERGY"
        elif best_overlap == 0.0 and evidence_items[0].bm25_raw <= 0.0:
            is_ood = True
            reason = "ABSTAIN_OOD_ZERO_TERM_SUPPORT"

        return OodAssessment(
            is_ood=is_ood,
            free_energy=free_energy,
            energy_threshold=self._energy_threshold,
            temperature=self._temperature,
            max_calibrated_prob=max_prob,
            domain_overlap_ratio=best_overlap,
            reason_code=reason,
            logits_used=tuple(logits),
        )

    def build_grounded_draft(self, evidence_items: Sequence[GroundingEvidenceItem]) -> str:
        lines: List[str] = []
        for idx, item in enumerate(evidence_items[:3], 1):
            lines.append(f"[{idx}] 依据[{item.plan_id}#v{item.edition_version}/{item.clause_id}]：{item.action_text}")
        return "\n".join(lines)

    def verify(
        self,
        query_text: str,
        evidence_items: Iterable[GroundingEvidenceItem],
        candidate_draft: Optional[str] = None,
    ) -> GroundingReport:
        ev_list = list(evidence_items)
        ood = self.assess_ood(query_text, ev_list)
        if ood.is_ood:
            return GroundingReport(
                decision="REFUSED_OOD",
                abstained=True,
                abstain_reason=ood.reason_code,
                checklist_sentences=(),
                rejected_sentences=(),
                cited_clause_ids=(),
                cited_plan_ids=(),
                grounding_coverage=0.0,
                ood_assessment=ood,
            )

        draft = candidate_draft if candidate_draft is not None else self.build_grounded_draft(ev_list)
        sentences = split_checklist_sentences(draft)
        if not sentences:
            return GroundingReport(
                decision="REFUSED_NO_GROUNDED_EVIDENCE",
                abstained=True,
                abstain_reason="EMPTY_DRAFT",
                checklist_sentences=(),
                rejected_sentences=(),
                cited_clause_ids=(),
                cited_plan_ids=(),
                grounding_coverage=0.0,
                ood_assessment=ood,
            )

        verified: List[GroundedSentence] = []
        rejected: List[GroundedSentence] = []
        for idx, sent in enumerate(sentences):
            outcome = self._verify_single_sentence(idx, sent, ev_list)
            if outcome.grounded:
                verified.append(outcome)
            else:
                rejected.append(outcome)

        total = len(sentences)
        coverage = len(verified) / total if total > 0 else 0.0
        if not verified:
            return GroundingReport(
                decision="REFUSED_NO_GROUNDED_EVIDENCE",
                abstained=True,
                abstain_reason="ALL_SENTENCES_UNGROUNDED",
                checklist_sentences=(),
                rejected_sentences=tuple(rejected),
                cited_clause_ids=(),
                cited_plan_ids=(),
                grounding_coverage=0.0,
                ood_assessment=ood,
            )

        cited_clauses = tuple(dict.fromkeys(s.cited_clause_id for s in verified if s.cited_clause_id))
        cited_plans = tuple(dict.fromkeys(s.cited_plan_id for s in verified if s.cited_plan_id))
        return GroundingReport(
            decision="CHECKLIST_ISSUED",
            abstained=False,
            abstain_reason=None,
            checklist_sentences=tuple(verified),
            rejected_sentences=tuple(rejected),
            cited_clause_ids=cited_clauses,
            cited_plan_ids=cited_plans,
            grounding_coverage=coverage,
            ood_assessment=ood,
        )

    def _verify_single_sentence(
        self,
        sentence_index: int,
        sentence: str,
        evidence_items: Sequence[GroundingEvidenceItem],
    ) -> GroundedSentence:
        sent_tokens = _extract_bigrams(sentence)
        sent_fans = {m.group(0).upper() for m in _FAN_TOKEN_RE.finditer(sentence)}
        sent_speeds = [float(m.group(1)) for m in _SPEED_TOKEN_RE.finditer(sentence)]

        best_item: Optional[GroundingEvidenceItem] = None
        best_score = -1.0
        best_status = "UNGROUNDED_SENTENCE"

        for item in evidence_items:
            ev_tokens = _extract_bigrams(item.action_text)
            overlap = len(sent_tokens & ev_tokens) / max(1, len(sent_tokens))

            # Verify fan IDs mentioned in sentence belong to the cited evidence item.
            if sent_fans and not sent_fans.issubset({f.upper() for f in item.fan_ids}):
                if overlap > best_score:
                    best_status = "FAN_ID_MISMATCH"
                continue

            # Verify numeric wind speed mentioned in sentence matches evidence within tolerance.
            if sent_speeds:
                if not any(abs(spd - item.wind_speed_mps) <= 0.15 for spd in sent_speeds):
                    if overlap > best_score:
                        best_status = "WIND_SPEED_MISMATCH"
                    continue

            # Guard against directional contradiction (e.g., recommending reverse when SOP forbids it).
            if "反转" in sentence and "反转" not in item.action_text and item.direction != "reverse":
                best_status = "DIRECTION_MISMATCH"
                continue

            if overlap > best_score:
                best_score = overlap
                best_item = item

        if best_item is None or best_score < self._min_sentence_overlap:
            return GroundedSentence(
                sentence_index=sentence_index,
                text=sentence,
                grounded=False,
                cited_clause_id=None,
                cited_plan_id=None,
                cited_edition_version=None,
                lexical_overlap=max(0.0, best_score),
                status_code=best_status if best_item is None else "LOW_EVIDENCE_OVERLAP",
            )

        return GroundedSentence(
            sentence_index=sentence_index,
            text=sentence,
            grounded=True,
            cited_clause_id=best_item.clause_id,
            cited_plan_id=best_item.plan_id,
            cited_edition_version=best_item.edition_version,
            lexical_overlap=best_score,
            status_code="GROUNDED",
        )
