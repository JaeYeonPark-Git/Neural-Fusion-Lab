"""Synthetic directed financial transaction network generators and fraud-ring injectors."""
from __future__ import annotations

import numpy as np


def generate_financial_network(
    num_nodes: int,
    avg_out_degree: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Return a sparse binary directed transaction network (acyclic baseline flow).

    Using a random topological ordering (`rank`) mirrors hierarchical payment
    flows (upstream suppliers -> intermediaries -> consumers) so baseline traffic
    contains rich diamonds, stars, and paths without accidental circular-trading rings.
    """
    rng = np.random.default_rng(seed)
    # Expected edges in upper-triangular DAG is p * N*(N-1)/2 = avg_out_degree * N
    prob = min(0.6, (2.0 * avg_out_degree) / max(1, num_nodes - 1))
    rank = rng.permutation(num_nodes)
    forward_mask = rank[:, None] < rank[None, :]
    adj = ((rng.random((num_nodes, num_nodes)) < prob) & forward_mask).astype(np.float32)
    return adj


def inject_fraud_ring(
    adj: np.ndarray,
    mode: str = "exact_3",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject a circular-trading fraud ring into a copy of `adj`.

    Modes:
      - `exact_3`: clean 3-node cycle (u0 -> u1 -> u2 -> u0).
      - `shell_4`: 4-node cycle routed via a shell intermediary (u0 -> u1 -> u2 -> u3 -> u0).
      - `noisy_bidir`: camouflaged wash-trading cycle without a directed 3-cycle (u0 <-> u1 <-> u2).
    """
    out = adj.copy()
    rng = np.random.default_rng(seed)
    k = 4 if mode == "shell_4" else 3
    ring = rng.choice(out.shape[0], size=k, replace=False)

    # Clear internal edges among ring nodes so obfuscated motifs contain no accidental 3-cycle.
    out[np.ix_(ring, ring)] = 0.0

    if mode == "exact_3":
        u0, u1, u2 = ring
        out[u0, u1] = out[u1, u2] = out[u2, u0] = 1.0
    elif mode == "shell_4":
        u0, u1, u2, u3 = ring
        out[u0, u1] = out[u1, u2] = out[u2, u3] = out[u3, u0] = 1.0
    elif mode == "noisy_bidir":
        u0, u1, u2 = ring
        out[u0, u1] = out[u1, u0] = 1.0
        out[u1, u2] = out[u2, u1] = 1.0
    else:
        raise ValueError(f"Unsupported injection mode: {mode}")

    return out, ring
