"""Exact subgraph isomorphism detector for circular-trading 3-cycles."""
from __future__ import annotations

import time
import numpy as np

try:
    import networkx as nx
    from networkx.algorithms import isomorphism
    _HAS_NETWORKX = True
except ImportError:
    _HAS_NETWORKX = False


class ExactPatternDetector:
    """Detects exact directed 3-cycle motifs (A -> B -> C -> A) in transaction networks."""

    def detect_3cycles(
        self, adj: np.ndarray, use_networkx: bool | None = None
    ) -> tuple[list[tuple[int, int, int]], np.ndarray, float]:
        """
        Find all unique directed 3-cycles in `adj`.

        Returns:
          (cycles, node_mask, elapsed_ms)
        """
        t0 = time.perf_counter()
        use_nx = _HAS_NETWORKX if use_networkx is None else (use_networkx and _HAS_NETWORKX)
        n = adj.shape[0]
        cycles: list[tuple[int, int, int]] = []

        if use_nx:
            graph = nx.from_numpy_array(adj, create_using=nx.DiGraph)
            pattern = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
            matcher = isomorphism.DiGraphMatcher(graph, pattern)
            seen: set[tuple[int, int, int]] = set()
            for mapping in matcher.subgraph_isomorphisms_iter():
                triad = tuple(sorted(mapping.keys()))
                if triad not in seen:
                    seen.add(triad)
                    cycles.append(triad)
        else:
            out_nbrs = [np.flatnonzero(adj[i] > 0) for i in range(n)]
            for u in range(n):
                for v in out_nbrs[u]:
                    v_int = int(v)
                    if v_int <= u:
                        continue
                    for w in out_nbrs[v_int]:
                        w_int = int(w)
                        if w_int <= u or w_int == v_int:
                            continue
                        if adj[w_int, u] > 0:
                            cycles.append((u, v_int, w_int))

        mask = np.zeros(n, dtype=bool)
        for u, v, w in cycles:
            mask[[u, v, w]] = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return cycles, mask, elapsed_ms
