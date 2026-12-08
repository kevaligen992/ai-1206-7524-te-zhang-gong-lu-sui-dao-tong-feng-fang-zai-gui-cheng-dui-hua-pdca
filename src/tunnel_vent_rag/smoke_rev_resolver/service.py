"""SOP revision-chain DAG cycle breaker, half-open UTC window validator, and overlap detector."""

from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .contracts import (
    BlockedRevisionRecord,
    CycleDiagnostic,
    RevisionEditionNode,
    RevisionOverlapDiagnostic,
    RevisionResolveResult,
    parse_utc_epoch_seconds,
)


class SmokeRevResolverService:
    """Resolves valid non-revoked SOP editions with config_hash-bound caching."""

    def __init__(self, initial_config_hash: str = "seed-init") -> None:
        self._active_config_hash = initial_config_hash
        self._cache: Dict[Tuple[object, ...], RevisionResolveResult] = {}
        self._invalidations: int = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidations

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    def resolve(
        self,
        editions: Iterable[RevisionEditionNode],
        as_of_utc: str,
        config_hash: Optional[str] = None,
    ) -> RevisionResolveResult:
        query_epoch = parse_utc_epoch_seconds(as_of_utc)
        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        nodes = sorted(editions, key=lambda n: n.plan_id)
        cache_sig = tuple(
            (
                n.plan_id,
                n.edition_version,
                n.status,
                n.supersedes_plan_id,
                n.superseded_by,
                n.effective_start_utc,
                n.effective_end_utc,
            )
            for n in nodes
        )
        cache_key = (effective_hash, query_epoch, cache_sig)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return RevisionResolveResult(
                config_hash=cached.config_hash,
                query_epoch_utc=cached.query_epoch_utc,
                valid_plan_ids=cached.valid_plan_ids,
                blocked_records=cached.blocked_records,
                broken_cycles=cached.broken_cycles,
                overlaps=cached.overlaps,
                topological_order=cached.topological_order,
                cache_hit=True,
                metadata={"invalidations": self._invalidations},
            )

        node_map: Dict[str, RevisionEditionNode] = {n.plan_id: n for n in nodes}
        broken_cycles, kept_edges = self._break_revision_cycles(nodes)
        topo_order = self._kahn_topological_sort(node_map.keys(), kept_edges)

        # Any plan referenced as superseded_by or supersedes_plan_id of an active plan is implicitly superseded.
        implicitly_superseded: Set[str] = set()
        for src, dst in kept_edges:
            if src in node_map and node_map[src].status == "active":
                implicitly_superseded.add(dst)

        valid_ids: List[str] = []
        blocked: List[BlockedRevisionRecord] = []
        active_in_window_nodes: List[RevisionEditionNode] = []

        for node in nodes:
            status_norm = node.status.strip().lower()
            start_ep, end_ep = node.window_epochs()

            if status_norm == "revoked":
                blocked.append(BlockedRevisionRecord(node.plan_id, status_norm, "PLAN_REVOKED"))
                continue
            if status_norm == "superseded" or node.superseded_by:
                blocked.append(BlockedRevisionRecord(node.plan_id, status_norm, "PLAN_SUPERSEDED"))
                continue
            if node.plan_id in implicitly_superseded:
                blocked.append(BlockedRevisionRecord(node.plan_id, status_norm, "SUPERSEDED_BY_NEWER_EDITION"))
                continue
            if status_norm != "active":
                blocked.append(BlockedRevisionRecord(node.plan_id, status_norm, "PLAN_NOT_ACTIVE"))
                continue
            if query_epoch < start_ep:
                blocked.append(BlockedRevisionRecord(node.plan_id, status_norm, "BEFORE_EFFECTIVE_WINDOW"))
                continue
            if query_epoch >= end_ep:
                blocked.append(BlockedRevisionRecord(node.plan_id, status_norm, "EXPIRED_AT_OR_AFTER_END"))
                continue

            valid_ids.append(node.plan_id)
            active_in_window_nodes.append(node)

        overlaps = self._detect_window_overlaps(active_in_window_nodes)
        result = RevisionResolveResult(
            config_hash=effective_hash,
            query_epoch_utc=query_epoch,
            valid_plan_ids=tuple(valid_ids),
            blocked_records=tuple(blocked),
            broken_cycles=tuple(broken_cycles),
            overlaps=tuple(overlaps),
            topological_order=tuple(topo_order),
            cache_hit=False,
            metadata={"invalidations": self._invalidations},
        )
        self._cache[cache_key] = result
        return result

    @staticmethod
    def _break_revision_cycles(
        nodes: Sequence[RevisionEditionNode],
    ) -> Tuple[List[CycleDiagnostic], List[Tuple[str, str]]]:
        node_ids = {n.plan_id for n in nodes}
        adj: Dict[str, List[str]] = {n.plan_id: [] for n in nodes}
        for n in nodes:
            if n.supersedes_plan_id and n.supersedes_plan_id in node_ids:
                adj[n.plan_id].append(n.supersedes_plan_id)
        for pid in adj:
            adj[pid].sort()

        color: Dict[str, int] = {pid: 0 for pid in adj}  # 0=unvisited, 1=visiting, 2=done
        cycles: List[CycleDiagnostic] = []
        broken_edges: Set[Tuple[str, str]] = set()

        for start_pid in sorted(adj):
            if color[start_pid] != 0:
                continue
            stack: List[Tuple[str, int]] = [(start_pid, 0)]
            path: List[str] = [start_pid]
            color[start_pid] = 1

            while stack:
                curr, edge_idx = stack[-1]
                neighbors = adj[curr]
                if edge_idx < len(neighbors):
                    stack[-1] = (curr, edge_idx + 1)
                    nxt = neighbors[edge_idx]
                    if nxt == curr:
                        edge = (curr, nxt)
                        if edge not in broken_edges:
                            broken_edges.add(edge)
                            cycles.append(CycleDiagnostic((curr, nxt), edge, "SELF_LOOP_BROKEN"))
                        continue
                    if color[nxt] == 1:
                        pos = path.index(nxt)
                        cyc = tuple(path[pos:] + [nxt])
                        edge = (curr, nxt)
                        if edge not in broken_edges:
                            broken_edges.add(edge)
                            cycles.append(CycleDiagnostic(cyc, edge, "CYCLE_BROKEN"))
                    elif color[nxt] == 0:
                        color[nxt] = 1
                        path.append(nxt)
                        stack.append((nxt, 0))
                else:
                    color[curr] = 2
                    stack.pop()
                    path.pop()

        kept_edges: List[Tuple[str, str]] = []
        for src in sorted(adj):
            for dst in adj[src]:
                if (src, dst) not in broken_edges:
                    kept_edges.append((src, dst))
        return cycles, kept_edges

    @staticmethod
    def _kahn_topological_sort(
        node_ids: Iterable[str],
        edges: Sequence[Tuple[str, str]],
    ) -> List[str]:
        all_ids = sorted(node_ids)
        indeg: Dict[str, int] = {nid: 0 for nid in all_ids}
        out_adj: Dict[str, List[str]] = {nid: [] for nid in all_ids}
        for src, dst in edges:
            out_adj[src].append(dst)
            indeg[dst] += 1

        q = deque(sorted(nid for nid, deg in indeg.items() if deg == 0))
        order: List[str] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for nxt in sorted(out_adj[cur]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        return order

    @staticmethod
    def _detect_window_overlaps(
        active_nodes: Sequence[RevisionEditionNode],
    ) -> List[RevisionOverlapDiagnostic]:
        grouped: Dict[Tuple[str, str, str], List[RevisionEditionNode]] = {}
        for node in active_nodes:
            key = (node.section_id, node.bore, node.hazard_mode)
            grouped.setdefault(key, []).append(node)

        overlaps: List[RevisionOverlapDiagnostic] = []
        for scope_key, bucket in sorted(grouped.items()):
            ordered = sorted(bucket, key=lambda n: (n.window_epochs()[0], n.plan_id))
            for i in range(len(ordered)):
                s1, e1 = ordered[i].window_epochs()
                for j in range(i + 1, len(ordered)):
                    s2, e2 = ordered[j].window_epochs()
                    ov_start = max(s1, s2)
                    ov_end = min(e1, e2)
                    if ov_start < ov_end:
                        overlaps.append(
                            RevisionOverlapDiagnostic(
                                scope_key=scope_key,
                                first_plan_id=ordered[i].plan_id,
                                second_plan_id=ordered[j].plan_id,
                                overlap_start_utc=ov_start,
                                overlap_end_utc=ov_end,
                            )
                        )
        return overlaps
