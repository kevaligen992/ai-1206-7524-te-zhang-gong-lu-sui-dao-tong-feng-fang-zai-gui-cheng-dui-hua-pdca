"""Sentence-level citation grounding verifier and Helmholtz free-energy OOD gate."""

import dataclasses
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .contracts import (
    ActionEffect,
    ChecklistAction,
    DamperContradiction,
    GroundedSentence,
    GroundingEvidenceItem,
    GroundingReport,
    InterlockEdge,
    OodAssessment,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；!?])\s*|\n+")
_FAN_TOKEN_RE = re.compile(r"(?:JF-[NS]\d+|AX-V\d+)", re.IGNORECASE)
_SPEED_TOKEN_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*m/s", re.IGNORECASE)
_DAMPER_DEVICE = r"(?:排烟风阀|防火阀|风阀|风门)"
_DAMPER_STATE_AFTER_RE = re.compile(
    _DAMPER_DEVICE + r"[^，。；,;]{0,8}?(全开|开启|打开|处于开启|全关|关闭|处于关闭|闭合)",
    re.IGNORECASE,
)
_DAMPER_STATE_BEFORE_RE = re.compile(
    r"(开启|打开|关闭|闭合)[^，。；,;]{0,10}?" + _DAMPER_DEVICE,
    re.IGNORECASE,
)
_DAMPER_OPEN_WORDS = frozenset({"全开", "开启", "打开", "处于开启"})
_DAMPER_CLOSED_WORDS = frozenset({"全关", "关闭", "处于关闭", "闭合"})
_DAMPER_STATE_ALIASES = {
    "open": "open",
    "opened": "open",
    "close": "closed",
    "closed": "closed",
    "shut": "closed",
}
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


def detect_damper_state(text: str) -> Optional[str]:
    """Extract an explicitly asserted damper state (``open``/``closed``) from a sentence."""
    asserted: Optional[str] = None
    # An explicit state *after* the device ("风阀全关") is the most specific assertion,
    # so it is evaluated last and wins over a leading verb ("开启…风阀").
    for pattern in (_DAMPER_STATE_BEFORE_RE, _DAMPER_STATE_AFTER_RE):
        for match in pattern.finditer(text):
            word = match.group(1)
            if word in _DAMPER_OPEN_WORDS:
                asserted = "open"
            elif word in _DAMPER_CLOSED_WORDS:
                asserted = "closed"
    return asserted


def normalize_damper_state(raw: str) -> str:
    """Normalize a glossary damper state to the canonical ``open``/``closed`` axis."""
    return _DAMPER_STATE_ALIASES.get(str(raw).strip().lower(), str(raw).strip().lower())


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
        valid_plan_ids: Optional[Sequence[str]] = None,
        invalid_clause_ids: Sequence[str] = (),
        invalid_plan_ids: Sequence[str] = (),
    ) -> GroundingReport:
        """Verify a disposal-checklist draft and sign only interlock-complete actions.

        Redlining rules enforced here (any violation drops the affected action or the
        whole checklist, never silently "just" one fan/damper step):

        * A clause whose plan has expired or been revoked/superseded at issuance time
          (``valid_plan_ids`` revalidated against the live vault) is not eligible for
          signature; an invalidated clause (``invalid_clause_ids``) is likewise dropped.
        * A draft sentence asserting a damper state opposite to the cited clause is
          never signed; if the contradiction is load-bearing for a dependent action the
          whole checklist is stopped (``STOPPED_INCONSISTENT_ACTIONS``).
        * An action that another action's interlock depends on is never dropped in
          isolation: either the dependent action is withheld with it
          (``PARTIAL_CHECKLIST_ISSUED``) or the whole checklist is stopped.
        """
        ev_list = list(evidence_items)
        invalid_clause_set = {str(c) for c in invalid_clause_ids}
        invalid_plan_set = {str(p) for p in invalid_plan_ids}
        valid_plan_set = {str(p) for p in valid_plan_ids} if valid_plan_ids is not None else None

        ood = self.assess_ood(query_text, ev_list)
        empty_extra = dict(
            issued_actions=(),
            withheld_actions=(),
            interlock_edges=(),
            damper_contradictions=(),
        )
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
                **empty_extra,
            )

        eligible_items, ineligible_flags = self._filter_eligible_at_issuance(
            ev_list,
            valid_plan_ids=valid_plan_set,
            invalid_clause_ids=invalid_clause_set,
            invalid_plan_ids=invalid_plan_set,
        )
        if not eligible_items:
            return GroundingReport(
                decision="REFUSED_EXPIRED_CLAUSE_AT_ISSUANCE",
                abstained=True,
                abstain_reason="ALL_CLAUSES_INVALID_AT_ISSUANCE",
                checklist_sentences=(),
                rejected_sentences=(),
                cited_clause_ids=(),
                cited_plan_ids=(),
                grounding_coverage=0.0,
                ood_assessment=ood,
                **empty_extra,
            )

        draft = candidate_draft if candidate_draft is not None else self.build_grounded_draft(eligible_items)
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
                **empty_extra,
            )

        evidence_by_clause = {item.clause_id: item for item in eligible_items}
        verified: List[GroundedSentence] = []
        rejected: List[GroundedSentence] = []
        contradictions: List[DamperContradiction] = []
        contradicted_sentences: List[GroundedSentence] = []
        for idx, sent in enumerate(sentences):
            outcome = self._verify_single_sentence(idx, sent, eligible_items, evidence_by_clause)
            if outcome.status_code == "DAMPER_STATE_CONTRADICTION":
                contradicted_sentences.append(outcome)
                contradictions.append(
                    DamperContradiction(
                        sentence_index=outcome.sentence_index,
                        text=outcome.text,
                        cited_clause_id=outcome.cited_clause_id,
                        expected_damper_state=outcome.expected_damper_state,
                        asserted_damper_state=outcome.asserted_damper_state or "",
                    )
                )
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
                **empty_extra,
            )

        all_actions, dependency_edge_list = self._build_actions(
            verified + contradicted_sentences, evidence_by_clause
        )
        signed_actions, withheld_actions, stopped, contradicted_actions = self._resolve_interlock(
            all_actions, evidence_by_clause, contradictions=tuple(contradictions)
        )
        edges = tuple(dependency_edge_list)

        if stopped:
            reason = (
                "DAMPER_STATE_CONTRADICTION"
                if contradicted_actions
                else "INTERLOCK_PREMISE_MISSING"
            )
            return GroundingReport(
                decision="STOPPED_INCONSISTENT_ACTIONS",
                abstained=True,
                abstain_reason=reason,
                checklist_sentences=(),
                rejected_sentences=tuple(rejected),
                cited_clause_ids=(),
                cited_plan_ids=(),
                grounding_coverage=0.0,
                ood_assessment=ood,
                withheld_actions=tuple(withheld_actions),
                interlock_edges=edges,
                damper_contradictions=tuple(contradictions),
                metadata={"ineligible_at_issuance": [f.to_dict() for f in ineligible_flags]},
            )

        signed_ids = {a.cited_clause_id for a in signed_actions}
        signed_sentences = tuple(s for s in verified if s.cited_clause_id in signed_ids)
        cited_clauses = tuple(dict.fromkeys(a.cited_clause_id for a in signed_actions))
        cited_plans = tuple(dict.fromkeys(a.cited_plan_id for a in signed_actions))
        decision = "CHECKLIST_ISSUED" if not withheld_actions else "PARTIAL_CHECKLIST_ISSUED"
        return GroundingReport(
            decision=decision,
            abstained=False,
            abstain_reason="INTERLOCK_DEPENDENCY_WITHHELD" if withheld_actions else None,
            checklist_sentences=signed_sentences,
            rejected_sentences=tuple(rejected),
            cited_clause_ids=cited_clauses,
            cited_plan_ids=cited_plans,
            grounding_coverage=coverage,
            ood_assessment=ood,
            issued_actions=tuple(signed_actions),
            withheld_actions=tuple(withheld_actions),
            interlock_edges=edges,
            damper_contradictions=tuple(contradictions),
            metadata={"ineligible_at_issuance": [f.to_dict() for f in ineligible_flags]},
        )

    def _verify_single_sentence(
        self,
        sentence_index: int,
        sentence: str,
        evidence_items: Sequence[GroundingEvidenceItem],
        evidence_by_clause: Optional[Dict[str, GroundingEvidenceItem]] = None,
    ) -> GroundedSentence:
        del evidence_by_clause  # retained for API symmetry; matching uses evidence_items
        sent_tokens = _extract_bigrams(sentence)
        sent_fans = {m.group(0).upper() for m in _FAN_TOKEN_RE.finditer(sentence)}
        sent_speeds = [float(m.group(1)) for m in _SPEED_TOKEN_RE.finditer(sentence)]
        asserted_damper = detect_damper_state(sentence)

        best_item: Optional[GroundingEvidenceItem] = None
        best_score = -1.0
        best_status = "UNGROUNDED_SENTENCE"
        best_expected_damper: Optional[str] = None
        damper_contradicted = False

        for item in evidence_items:
            ev_tokens = _extract_bigrams(item.action_text)
            overlap = len(sent_tokens & ev_tokens) / max(1, len(sent_tokens))
            expected_damper = normalize_damper_state(item.damper_state)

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

            # Guard against a damper state that is opposite to the cited SOP clause.
            if asserted_damper is not None and expected_damper != asserted_damper:
                if overlap > best_score:
                    best_score = overlap
                    best_item = item
                    best_expected_damper = expected_damper
                    damper_contradicted = True
                    best_status = "DAMPER_STATE_CONTRADICTION"
                continue

            if overlap > best_score:
                best_score = overlap
                best_item = item
                best_expected_damper = expected_damper
                damper_contradicted = False
                best_status = "GROUNDED"

        if damper_contradicted and best_item is not None:
            # A wrong damper stroke is never signable even if the wording otherwise matches.
            return GroundedSentence(
                sentence_index=sentence_index,
                text=sentence,
                grounded=False,
                cited_clause_id=best_item.clause_id,
                cited_plan_id=best_item.plan_id,
                cited_edition_version=best_item.edition_version,
                lexical_overlap=max(0.0, best_score),
                status_code="DAMPER_STATE_CONTRADICTION",
                asserted_damper_state=asserted_damper,
                expected_damper_state=best_expected_damper,
            )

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
            asserted_damper_state=asserted_damper,
            expected_damper_state=best_expected_damper,
        )

    @staticmethod
    def _filter_eligible_at_issuance(
        items: Sequence[GroundingEvidenceItem],
        *,
        valid_plan_ids: Optional[set[str]],
        invalid_clause_ids: set[str],
        invalid_plan_ids: set[str],
    ) -> Tuple[List[GroundingEvidenceItem], List["_IssuanceIneligibility"]]:
        """Drop clauses whose plan window expired or was revoked/superseded at issuance."""
        eligible: List[GroundingEvidenceItem] = []
        ineligible: List["_IssuanceIneligibility"] = []
        for item in items:
            reason: Optional[str] = None
            if item.clause_id in invalid_clause_ids:
                reason = "CLAUSE_INVALID_AT_ISSUANCE"
            elif item.plan_id in invalid_plan_ids:
                reason = "PLAN_INVALID_AT_ISSUANCE"
            elif valid_plan_ids is not None and item.plan_id not in valid_plan_ids:
                reason = "PLAN_NOT_VALID_AT_ISSUANCE"
            if reason is None:
                eligible.append(item)
            else:
                ineligible.append(_IssuanceIneligibility(item.clause_id, item.plan_id, reason))
        return eligible, ineligible

    def _build_actions(
        self,
        verified: Sequence[GroundedSentence],
        evidence_by_clause: Dict[str, GroundingEvidenceItem],
    ) -> Tuple[List[ChecklistAction], List[InterlockEdge]]:
        """Build signed-candidate actions.

        A dependent action stays a candidate even when its prerequisite is absent so
        that the closure can withhold it explicitly; only prerequisite IDs that resolve
        to a known clause are indexed.
        """
        actions: List[ChecklistAction] = []
        edges: List[InterlockEdge] = []
        for sent in verified:
            if not sent.cited_clause_id:
                continue
            item = evidence_by_clause.get(sent.cited_clause_id)
            if item is None:
                continue
            declared_prereqs = tuple(
                p for p in item.interlock_prerequisites if p in evidence_by_clause
            )
            actions.append(
                ChecklistAction(
                    action_index=len(actions),
                    statement=sent.text,
                    cited_clause_id=item.clause_id,
                    cited_plan_id=item.plan_id,
                    cited_edition_version=item.edition_version,
                    effect=ActionEffect(
                        clause_id=item.clause_id,
                        plan_id=item.plan_id,
                        edition_version=item.edition_version,
                        fan_ids=item.fan_ids,
                        wind_speed_mps=item.wind_speed_mps,
                        direction=item.direction,
                        damper_state=normalize_damper_state(item.damper_state),
                    ),
                    prerequisite_clause_ids=declared_prereqs,
                    prerequisite_plan_ids=tuple(
                        dict.fromkeys(evidence_by_clause[p].plan_id for p in declared_prereqs)
                    ),
                )
            )
            for prereq_id in declared_prereqs:
                edges.append(InterlockEdge(sent.cited_clause_id, prereq_id))
        return actions, edges

    def _resolve_interlock(
        self,
        actions: Sequence[ChecklistAction],
        evidence_by_clause: Dict[str, GroundingEvidenceItem],
        contradictions: Sequence[DamperContradiction] = (),
    ) -> Tuple[List[ChecklistAction], List[ChecklistAction], bool, List[ChecklistAction]]:
        """Close the signed set under prerequisite edges; never drop a premise alone.

        A prerequisite action (e.g. a damper stroke enabling a cross-passage interlock)
        is never removed while a dependent action keeps standing on its own. The
        dependency closure therefore returns:

        * actions that remain independently executable and correctly grounded, and
        * actions withheld because their required premise is absent (ungrounded,
          contradicted, or expired at issuance).

        If the closure leaves at least one independently executable action, that closed
        subset is issued (``PARTIAL``); if nothing survives, the whole checklist is
        stopped instead of issuing a premise-free fragment.
        """
        contradicted_ids = {c.cited_clause_id for c in contradictions if c.cited_clause_id}
        issued_ids = {
            a.cited_clause_id
            for a in actions
            if a.cited_clause_id not in contradicted_ids
        }
        changed = True
        while changed:
            changed = False
            for action in actions:
                if action.cited_clause_id not in issued_ids:
                    continue
                if any(p not in issued_ids for p in action.prerequisite_clause_ids):
                    issued_ids.discard(action.cited_clause_id)
                    changed = True

        signed = [a for a in actions if a.cited_clause_id in issued_ids]
        withheld: List[ChecklistAction] = []
        contradicted_actions: List[ChecklistAction] = []
        for action in actions:
            if action.cited_clause_id in issued_ids:
                continue
            missing = [p for p in action.prerequisite_clause_ids if p not in issued_ids]
            if not missing and action.cited_clause_id in contradicted_ids:
                contradicted_actions.append(
                    dataclasses.replace(action, withheld_reason="DAMPER_STATE_CONTRADICTION")
                )
            else:
                withheld.append(
                    dataclasses.replace(
                        action,
                        withheld_reason=(
                            "MISSING_PREREQUISITE:" + ",".join(sorted(missing))
                            if missing
                            else "DEPENDENT_ACTION_WITHHELD"
                        ),
                    )
                )

        if signed:
            return signed, withheld + contradicted_actions, False, contradicted_actions
        if contradicted_actions or withheld:
            # No independent premise can be signed; stop rather than imply a false premise.
            return [], withheld + contradicted_actions, True, contradicted_actions
        return [], [], False, contradicted_actions


class _IssuanceIneligibility:
    """Diagnostic record for a clause excluded because its plan was invalid at issuance."""

    __slots__ = ("clause_id", "plan_id", "reason_code")

    def __init__(self, clause_id: str, plan_id: str, reason_code: str) -> None:
        self.clause_id = clause_id
        self.plan_id = plan_id
        self.reason_code = reason_code

    def to_dict(self) -> Dict[str, str]:
        return {
            "clause_id": self.clause_id,
            "plan_id": self.plan_id,
            "reason_code": self.reason_code,
        }
