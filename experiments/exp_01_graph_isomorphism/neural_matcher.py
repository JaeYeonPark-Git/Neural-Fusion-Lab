"""Rooted Ego-Subgraph GIN (Graph Isomorphism Network) structural fraud-ring detector."""
from __future__ import annotations

import time
import numpy as np

from graph_utils import generate_financial_network, inject_fraud_ring

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


if _HAS_TORCH:
    class PyTorchDirectedGIN(nn.Module):
        """Optional PyTorch reference implementation of the 3-layer Directed Rooted GIN."""

        def __init__(self, in_dim: int = 4, hidden_dim: int = 16, eps: float = 0.1) -> None:
            super().__init__()
            self.eps = eps
            dims = [(in_dim, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, hidden_dim)]
            self.self_layers = nn.ModuleList([nn.Linear(a, b, bias=False) for a, b in dims])
            self.out_layers = nn.ModuleList([nn.Linear(a, b, bias=False) for a, b in dims])
            self.in_layers = nn.ModuleList([nn.Linear(a, b, bias=False) for a, b in dims])

        def forward(self, adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            h = x
            outs = []
            for ws, wo, wi in zip(self.self_layers, self.out_layers, self.in_layers):
                h = torch.relu((1.0 + self.eps) * ws(h) + adj @ wo(h) + adj.T @ wi(h))
                root_h = h[0] / (h[0].norm() + 1e-6)
                pool_h = h.mean(dim=0) / (h.mean(dim=0).norm() + 1e-6)
                outs.extend([root_h, pool_h])
            return torch.cat(outs, dim=0)


class RootedGINMatcher:
    """
    3-layer Directed Rooted Ego-Subgraph GIN with Jumping Knowledge readout.

    Standard 1-WL message passing at the full-graph node level cannot reliably count
    3- or 4-cycles. Tagging the candidate root node inside its 2-hop directed ego
    neighborhood (ID-GNN / rooted subgraph GIN) allows 3-layer sum-aggregation to
    capture cyclic return flow and generalize zero-shot from clean 3-cycles to
    obfuscated shell-4 and reciprocal wash-trade motifs.
    """

    def __init__(
        self,
        hidden_dim: int = 16,
        eps: float = 0.1,
        max_ego_nodes: int = 24,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.max_ego_nodes = max_ego_nodes

        rng = np.random.default_rng(seed)
        dims = [(4, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, hidden_dim)]
        self.weights: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for d_in, d_out in dims:
            scale = 1.0 / np.sqrt(d_in)
            self.weights.append((
                rng.normal(0.0, scale, (d_in, d_out)).astype(np.float32),
                rng.normal(0.0, scale, (d_in, d_out)).astype(np.float32),
                rng.normal(0.0, scale, (d_in, d_out)).astype(np.float32),
            ))

        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.probe_w: np.ndarray | None = None
        self.probe_b: float = 0.0

    def extract_ego_embedding(self, adj: np.ndarray, root: int) -> np.ndarray:
        """Compute the 3-layer Directed Rooted GIN embedding for node `root`."""
        out1 = np.flatnonzero(adj[root] > 0)
        in1 = np.flatnonzero(adj[:, root] > 0)
        nodes = [int(root)]
        seen = {int(root)}

        for arr in (out1, in1):
            for u in arr:
                u_int = int(u)
                if u_int not in seen:
                    seen.add(u_int)
                    nodes.append(u_int)
                if len(nodes) >= self.max_ego_nodes:
                    break
            if len(nodes) >= self.max_ego_nodes:
                break

        if len(nodes) < self.max_ego_nodes:
            for u in out1:
                for w in np.flatnonzero(adj[int(u)] > 0):
                    w_int = int(w)
                    if w_int not in seen:
                        seen.add(w_int)
                        nodes.append(w_int)
                    if len(nodes) >= self.max_ego_nodes:
                        break
                if len(nodes) >= self.max_ego_nodes:
                    break

        idx = np.asarray(nodes, dtype=int)
        sub = adj[np.ix_(idx, idx)]
        m = len(idx)

        out_deg = sub.sum(axis=1, keepdims=True)
        in_deg = sub.sum(axis=0, keepdims=True).T
        is_root = np.zeros((m, 1), dtype=np.float32)
        is_root[0, 0] = 1.0
        h = np.hstack([is_root, np.ones((m, 1), dtype=np.float32), np.log1p(out_deg), np.log1p(in_deg)])

        jk_parts = []
        for w_s, w_o, w_i in self.weights:
            h = np.maximum(0.0, (1.0 + self.eps) * (h @ w_s) + (sub @ h) @ w_o + (sub.T @ h) @ w_i)
            root_h = h[0]
            pool_h = h.mean(axis=0)
            jk_parts.append(root_h / (np.linalg.norm(root_h) + 1e-6))
            jk_parts.append(pool_h / (np.linalg.norm(pool_h) + 1e-6))
        return np.concatenate(jk_parts)

    def fit_clean_3cycles(
        self,
        num_train_graphs: int = 40,
        graph_size: int = 50,
        seed_base: int = 0,
    ) -> float:
        """
        Fit an L2-regularized linear probe ONLY on clean 3-cycles vs all non-ring
        background nodes (including high-degree hubs). Never exposes shell-4 or
        wash-trade motifs during training.
        """
        t0 = time.perf_counter()
        x_rows, y_rows = [], []
        for idx in range(num_train_graphs):
            base = generate_financial_network(graph_size, avg_out_degree=2.0, seed=seed_base + idx)
            adj, ring = inject_fraud_ring(base, mode="exact_3", seed=5000 + idx)
            ring_set = set(map(int, ring))
            for u in ring:
                x_rows.append(self.extract_ego_embedding(adj, int(u)))
                y_rows.append(1.0)
            for u in range(graph_size):
                if u not in ring_set:
                    x_rows.append(self.extract_ego_embedding(adj, u))
                    y_rows.append(0.0)

        x_mat = np.vstack(x_rows)
        y_vec = np.asarray(y_rows, dtype=np.float32)
        self.mu = x_mat.mean(axis=0)
        self.sd = x_mat.std(axis=0) + 1e-6
        x_norm = (x_mat - self.mu) / self.sd

        # Class-balanced weights so rare fraud nodes (3 vs 47) are learned cleanly
        pos_w = float((y_vec == 0).sum() / max(1, (y_vec == 1).sum()))
        sample_w = np.where(y_vec == 1, pos_w, 1.0).astype(np.float64)

        w = np.zeros(x_norm.shape[1], dtype=np.float64)
        b = 0.0
        for _ in range(600):
            logits = np.clip(x_norm @ w + b, -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            err = (probs - y_vec) * sample_w
            w -= 0.15 * ((x_norm.T @ err) / sample_w.sum() + 0.015 * w)
            b -= 0.15 * float(err.sum() / sample_w.sum())

        self.probe_w = w.astype(np.float32)
        self.probe_b = b
        return (time.perf_counter() - t0) * 1000.0

    def score_nodes(self, adj: np.ndarray) -> tuple[np.ndarray, float]:
        """Score every node's 2-hop ego-subgraph fraud-ring likelihood in [0, 1]."""
        if self.mu is None or self.sd is None or self.probe_w is None:
            raise RuntimeError("Call fit_clean_3cycles() before scoring graphs.")
        t0 = time.perf_counter()
        n = adj.shape[0]
        feats = np.vstack([self.extract_ego_embedding(adj, v) for v in range(n)])
        x_norm = (feats - self.mu) / self.sd
        logits = np.clip(x_norm @ self.probe_w + self.probe_b, -20.0, 20.0)
        scores = 1.0 / (1.0 + np.exp(-logits))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return scores, elapsed_ms
