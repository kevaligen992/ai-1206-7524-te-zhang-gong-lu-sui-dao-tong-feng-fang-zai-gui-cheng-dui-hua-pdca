"""Hybrid BM25 sparse + hashed dense similarity with scaling-invariant RRF fusion."""

import hashlib
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from .contracts import (
    ClauseCandidate,
    FusedClauseHit,
    FuseQuerySpec,
    FuseResult,
)

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]{2}|[\u4e00-\u9fff]")
_DENSE_DIM = 64


def _tokenize_for_index(text: str) -> List[str]:
    tokens: List[str] = []
    for m in re.finditer(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]+", text):
        chunk = m.group(0)
        if re.fullmatch(r"[A-Za-z0-9_+-]+", chunk):
            tokens.append(chunk.upper())
        else:
            if len(chunk) == 1:
                tokens.append(chunk)
            else:
                for i in range(len(chunk) - 1):
                    tokens.append(chunk[i : i + 2])
                for ch in chunk:
                    tokens.append(ch)
    return tokens


def _dense_embed(tokens: Sequence[str]) -> List[float]:
    vec = [0.0] * _DENSE_DIM
    if not tokens:
        return vec
    counts = Counter(tokens)
    for tok, freq in counts.items():
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:2], "big") % _DENSE_DIM
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        weight = 1.0 + math.log1p(freq)
        vec[bucket] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


def _cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    return max(-1.0, min(1.0, dot))


class VentClauseFuserService:
    """Computes sparse BM25 + dense semantic similarity and fuses them via RRF."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b

    def fuse(
        self,
        query: FuseQuerySpec,
        candidates: Iterable[ClauseCandidate],
    ) -> FuseResult:
        if query.rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")
        if query.sparse_scale <= 0.0 or query.dense_scale <= 0.0:
            raise ValueError("Score scaling factors must be strictly positive.")
        if query.top_k <= 0:
            raise ValueError("top_k must be positive.")

        pool = sorted(candidates, key=lambda c: c.clause_id)
        if not pool:
            return FuseResult(
                hits=(),
                candidate_pool_size=0,
                rrf_k=query.rrf_k,
                sparse_scale=query.sparse_scale,
                dense_scale=query.dense_scale,
            )

        query_tokens = self._build_query_tokens(query)
        doc_tokens_map: Dict[str, List[str]] = {
            c.clause_id: _tokenize_for_index(c.full_searchable_text())
            for c in pool
        }

        bm25_scores = self._compute_bm25_scores(pool, doc_tokens_map, query_tokens, query)
        dense_scores = self._compute_dense_scores(pool, doc_tokens_map, query_tokens, query)

        scaled_bm25 = {cid: score * query.sparse_scale for cid, score in bm25_scores.items()}
        scaled_dense = {cid: score * query.dense_scale for cid, score in dense_scores.items()}

        sparse_order = sorted(pool, key=lambda c: (-scaled_bm25[c.clause_id], c.clause_id))
        dense_order = sorted(pool, key=lambda c: (-scaled_dense[c.clause_id], c.clause_id))

        sparse_ranks: Dict[str, int] = {c.clause_id: rank for rank, c in enumerate(sparse_order, 1)}
        dense_ranks: Dict[str, int] = {c.clause_id: rank for rank, c in enumerate(dense_order, 1)}

        query_term_set = set(query_tokens)
        scored_hits: List[FusedClauseHit] = []
        for c in pool:
            s_rank = sparse_ranks[c.clause_id]
            d_rank = dense_ranks[c.clause_id]
            rrf = (
                query.sparse_weight / (query.rrf_k + s_rank)
                + query.dense_weight / (query.rrf_k + d_rank)
            )
            ips_denom = max(0.1, float(c.ips_weight))
            ips_score = rrf / ips_denom
            doc_set = set(doc_tokens_map[c.clause_id])
            matched = tuple(sorted(query_term_set & doc_set))[:12]

            scored_hits.append(
                FusedClauseHit(
                    clause_id=c.clause_id,
                    plan_id=c.plan_id,
                    edition_version=c.edition_version,
                    section_id=c.section_id,
                    bore=c.bore,
                    hazard_mode=c.hazard_mode,
                    action_text=c.action_text,
                    fan_ids=c.fan_ids,
                    wind_speed_mps=c.wind_speed_mps,
                    direction=c.direction,
                    damper_state=c.damper_state,
                    bm25_raw=scaled_bm25[c.clause_id],
                    dense_raw=scaled_dense[c.clause_id],
                    sparse_rank=s_rank,
                    dense_rank=d_rank,
                    rrf_score=rrf,
                    ips_debiased_score=ips_score,
                    matched_terms=matched,
                    cross_passages=c.cross_passages,
                    interlock_prerequisites=c.interlock_prerequisites,
                )
            )

        scored_hits.sort(key=lambda h: (-h.rrf_score, h.clause_id))
        return FuseResult(
            hits=tuple(scored_hits[: query.top_k]),
            candidate_pool_size=len(pool),
            rrf_k=query.rrf_k,
            sparse_scale=query.sparse_scale,
            dense_scale=query.dense_scale,
        )

    @staticmethod
    def _build_query_tokens(query: FuseQuerySpec) -> List[str]:
        tokens = _tokenize_for_index(query.query_text)
        for term in query.search_terms:
            tokens.extend(_tokenize_for_index(term))
        for hint in (
            query.target_bore,
            query.target_section,
            query.target_hazard,
            *query.target_fan_ids,
            *query.target_cross_passages,
        ):
            if hint:
                tokens.append(hint.upper())
        return tokens

    def _compute_bm25_scores(
        self,
        pool: Sequence[ClauseCandidate],
        doc_tokens_map: Dict[str, List[str]],
        query_tokens: Sequence[str],
        query: FuseQuerySpec,
    ) -> Dict[str, float]:
        num_docs = len(pool)
        doc_freqs: Counter[str] = Counter()
        doc_lengths: Dict[str, int] = {}
        tf_maps: Dict[str, Counter[str]] = {}

        for c in pool:
            toks = doc_tokens_map[c.clause_id]
            doc_lengths[c.clause_id] = len(toks)
            tf = Counter(toks)
            tf_maps[c.clause_id] = tf
            for term in tf:
                doc_freqs[term] += 1

        avg_dl = sum(doc_lengths.values()) / max(1, num_docs)
        unique_q = list(dict.fromkeys(query_tokens))
        scores: Dict[str, float] = {}

        for c in pool:
            dl = doc_lengths[c.clause_id]
            tf_map = tf_maps[c.clause_id]
            total = 0.0
            for term in unique_q:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = doc_freqs.get(term, 0)
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / max(1e-9, avg_dl)))
                total += idf * ((tf * (self._k1 + 1.0)) / max(1e-9, denom))

            # Structural slot alignment bonus inside sparse scorer
            if query.target_section and c.section_id.upper() == query.target_section.upper():
                total += 1.5
            if query.target_bore and c.bore.lower() == query.target_bore.lower():
                total += 1.0
            if query.target_hazard and c.hazard_mode.lower() == query.target_hazard.lower():
                total += 1.2
            if query.target_fan_ids and any(f in c.fan_ids for f in query.target_fan_ids):
                total += 1.8
            scores[c.clause_id] = total
        return scores

    @staticmethod
    def _compute_dense_scores(
        pool: Sequence[ClauseCandidate],
        doc_tokens_map: Dict[str, List[str]],
        query_tokens: Sequence[str],
        query: FuseQuerySpec,
    ) -> Dict[str, float]:
        q_vec = _dense_embed(query_tokens)
        scores: Dict[str, float] = {}
        for c in pool:
            d_vec = _dense_embed(doc_tokens_map[c.clause_id])
            cos = _cosine_similarity(q_vec, d_vec)
            # Add gentle structural compatibility alignment
            bonus = 0.0
            if query.target_bore and c.bore.lower() == query.target_bore.lower():
                bonus += 0.15
            if query.target_hazard and c.hazard_mode.lower() == query.target_hazard.lower():
                bonus += 0.15
            scores[c.clause_id] = cos + bonus
        return scores
