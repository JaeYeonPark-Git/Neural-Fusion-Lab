"""Reproducible benchmark: Exact 3-Cycle Matching vs Rooted Ego-Subgraph GIN."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure sibling imports work whether executed as script or module
EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exact_matcher import ExactPatternDetector
from graph_utils import generate_financial_network, inject_fraud_ring
from neural_matcher import RootedGINMatcher


def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    return float(
        np.mean(
            (pos_scores[:, None] > neg_scores[None, :])
            + 0.5 * (pos_scores[:, None] == neg_scores[None, :])
        )
    )


def run_scaling_benchmark(
    exact: ExactPatternDetector,
    gin: RootedGINMatcher,
    sizes: tuple[int, ...] = (20, 50, 100, 200, 500),
    graphs_per_size: int = 20,
) -> list[dict[str, float]]:
    rows = []
    for n in sizes:
        exact_times, gin_times = [], []
        for idx in range(graphs_per_size):
            base = generate_financial_network(n, avg_out_degree=2.0, seed=10_000 + n * 100 + idx)
            adj, _ = inject_fraud_ring(base, mode="exact_3", seed=20_000 + n * 100 + idx)
            _, _, t_exact = exact.detect_3cycles(adj)
            _, t_gin = gin.score_nodes(adj)
            exact_times.append(t_exact)
            gin_times.append(t_gin)
        rows.append({
            "n": n,
            "exact_ms": float(np.mean(exact_times)),
            "exact_std_ms": float(np.std(exact_times)),
            "gin_ms": float(np.mean(gin_times)),
            "gin_std_ms": float(np.std(gin_times)),
        })
    return rows


def run_motif_benchmark(
    exact: ExactPatternDetector,
    gin: RootedGINMatcher,
    graph_size: int = 100,
    graphs_per_mode: int = 30,
) -> list[dict[str, float | str]]:
    modes = [
        ("exact_3", "Clean 3-Cycle\n(A->B->C->A)"),
        ("shell_4", "Shell-4 Cycle\n(A->B->C->M->A)"),
        ("noisy_bidir", "Wash-Trade Ring\n(A<->B<->C)"),
    ]
    rows = []
    for mode, label in modes:
        exact_recalls = []
        pos_scores, neg_scores = [], []
        for idx in range(graphs_per_mode):
            base = generate_financial_network(graph_size, avg_out_degree=2.0, seed=30_000 + idx)
            adj, ring = inject_fraud_ring(base, mode=mode, seed=40_000 + idx)
            _, mask, _ = exact.detect_3cycles(adj)
            exact_recalls.append(float(np.mean(mask[ring])))

            scores, _ = gin.score_nodes(adj)
            pos_scores.extend(scores[ring].tolist())
            bg_mask = np.ones(graph_size, dtype=bool)
            bg_mask[ring] = False
            neg_scores.extend(scores[bg_mask].tolist())

        pos_arr = np.asarray(pos_scores)
        neg_arr = np.asarray(neg_scores)
        thr_10 = np.percentile(neg_arr, 90.0)
        thr_5 = np.percentile(neg_arr, 95.0)
        rows.append({
            "mode": mode,
            "label": label,
            "exact_recall": float(np.mean(exact_recalls)),
            "gin_auc": roc_auc(pos_arr, neg_arr),
            "gin_recall_10fpr": float(np.mean(pos_arr >= thr_10)),
            "gin_recall_5fpr": float(np.mean(pos_arr >= thr_5)),
        })
    return rows


def save_benchmark_chart(
    scaling_rows: list[dict[str, float]],
    motif_rows: list[dict[str, float | str]],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Runtime scaling
    ns = [r["n"] for r in scaling_rows]
    ex_ms = [r["exact_ms"] for r in scaling_rows]
    gin_ms = [r["gin_ms"] for r in scaling_rows]
    ax1.plot(ns, ex_ms, marker="o", lw=2.2, color="#2563eb", label="Exact 3-Cycle Matcher")
    ax1.plot(ns, gin_ms, marker="s", lw=2.2, color="#dc2626", label="Rooted Subgraph GIN (2-hop)")
    for x, y1, y2 in zip(ns, ex_ms, gin_ms):
        if x >= 100:
            ax1.annotate(f"{y1:.2f}ms", (x, y1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1d4ed8")
        ax1.annotate(f"{y2:.2f}ms", (x, y2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#b91c1c")
    ax1.set_title("Inference Runtime vs. Network Size (N)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_xlabel("Number of Nodes (N)", fontsize=10)
    ax1.set_ylabel("Mean Runtime per Graph (ms)", fontsize=10)
    ax1.set_ylim(0, max(max(ex_ms), max(gin_ms)) * 1.25)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper left", fontsize=9)

    # Right panel: Detection recall under motif obfuscation
    labels = [str(r["label"]) for r in motif_rows]
    exact_rec = [float(r["exact_recall"]) * 100.0 for r in motif_rows]
    gin_rec = [float(r["gin_recall_10fpr"]) * 100.0 for r in motif_rows]
    gin_auc_vals = [float(r["gin_auc"]) for r in motif_rows]

    x = np.arange(len(labels))
    width = 0.34
    b1 = ax2.bar(x - width / 2, exact_rec, width, color="#2563eb", label="Exact 3-Cycle Recall (%)")
    b2 = ax2.bar(x + width / 2, gin_rec, width, color="#dc2626", label="Rooted GIN Recall @10% FPR (%)")

    for bar, val in zip(b1, exact_rec):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    for bar, val, auc in zip(b2, gin_rec, gin_auc_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.1f}%\n(AUC {auc:.3f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b91c1c")

    ax2.set_title("Zero-Shot Detection Under Motif Obfuscation (N=100)", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Ring Node Recall (%)", fontsize=10)
    ax2.set_ylim(0, 138)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.5)

    plt.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_network_detection_chart(gin: RootedGINMatcher, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    n = 28
    base = generate_financial_network(n, avg_out_degree=1.8, seed=77)
    adj, ring = inject_fraud_ring(base, mode="shell_4", seed=88)
    scores, _ = gin.score_nodes(adj)
    ring_set = set(map(int, ring))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    # Circular layout placing shell_4 ring cleanly inside inner highlight circle
    pos = np.zeros((n, 2), dtype=np.float64)
    bg_nodes = [i for i in range(n) if i not in ring_set]
    for k, u in enumerate(bg_nodes):
        ang = 2.0 * np.pi * k / len(bg_nodes)
        r = 1.0 + 0.14 * np.sin(3 * ang)
        pos[u] = [r * np.cos(ang), r * np.sin(ang)]
    for k, u in enumerate(ring):
        ang = 2.0 * np.pi * k / len(ring) + np.pi / 4
        pos[int(u)] = [0.38 * np.cos(ang), 0.38 * np.sin(ang)]

    ring_edges = {(int(ring[i]), int(ring[(i + 1) % len(ring)])) for i in range(len(ring))}
    for u in range(n):
        for v in np.flatnonzero(adj[u] > 0):
            v_int = int(v)
            is_fraud = (u, v_int) in ring_edges
            ax1.annotate(
                "",
                xy=pos[v_int],
                xytext=pos[u],
                arrowprops=dict(
                    arrowstyle="-|>",
                    lw=2.2 if is_fraud else 0.8,
                    color="#dc2626" if is_fraud else "#94a3b8",
                    alpha=0.95 if is_fraud else 0.45,
                    shrinkA=8,
                    shrinkB=8,
                    connectionstyle="arc3,rad=0.08",
                ),
            )

    bg_arr = np.array(bg_nodes)
    ring_arr = np.array(list(ring), dtype=int)
    ax1.scatter(pos[bg_arr, 0], pos[bg_arr, 1], s=140, color="#cbd5e1", edgecolors="#475569", linewidths=1.0, zorder=3, label="Normal Accounts")
    ax1.scatter(pos[ring_arr, 0], pos[ring_arr, 1], s=260, color="#ef4444", edgecolors="#7f1d1d", linewidths=1.6, zorder=4, label="Obfuscated Shell-4 Ring (Exact VF2 Misses)")
    for u in range(n):
        ax1.text(pos[u, 0], pos[u, 1], str(u), ha="center", va="center", fontsize=7.5, fontweight="bold", color="#ffffff" if u in ring_set else "#0f172a", zorder=5)

    ax1.set_title("Synthetic Transaction Network (Shell-4 Ring Highlighted)", fontsize=11, fontweight="bold", pad=10)
    ax1.axis("off")
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8.5)

    # Right panel: Top-12 anomaly scores from Rooted GIN
    top_idx = np.argsort(scores)[::-1][:12][::-1]
    colors = ["#dc2626" if int(i) in ring_set else "#64748b" for i in top_idx]
    y_labels = [f"Node {int(i)}{' [RING]' if int(i) in ring_set else ''}" for i in top_idx]
    vals = scores[top_idx]
    ax2.barh(np.arange(len(top_idx)), vals, color=colors, height=0.65)
    for idx_y, val in enumerate(vals):
        ax2.text(val + 0.015, idx_y, f"{val:.3f}", va="center", fontsize=8.5, color="#0f172a")
    ax2.set_yticks(np.arange(len(top_idx)))
    ax2.set_yticklabels(y_labels, fontsize=8.5)
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Rooted GIN Fraud-Ring Probability", fontsize=9.5)
    ax2.set_title("Top-12 Ranked Nodes (Zero-Shot Shell-4 Detection)", fontsize=11, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    exact = ExactPatternDetector()
    gin = RootedGINMatcher(hidden_dim=16, eps=0.1, max_ego_nodes=24, seed=42)
    train_ms = gin.fit_clean_3cycles(num_train_graphs=30, graph_size=50, seed_base=0)

    scaling_rows = run_scaling_benchmark(exact, gin)
    motif_rows = run_motif_benchmark(exact, gin)

    assets_dir = REPO_ROOT / "assets"
    save_benchmark_chart(scaling_rows, motif_rows, assets_dir / "graph_isomorphism_benchmark.png")
    save_network_detection_chart(gin, assets_dir / "fraud_ring_detection.png")

    print(f"GIN clean 3-cycle probe fit time: {train_ms:.1f} ms")
    print("\n=== Runtime Scaling (20 unseen graphs per N) ===")
    print("| Nodes (N) | Exact 3-Cycle (ms) | Rooted Subgraph GIN (ms) |")
    print("| ---: | ---: | ---: |")
    for r in scaling_rows:
        print(f"| {r['n']} | {r['exact_ms']:.2f} +/- {r['exact_std_ms']:.2f} | {r['gin_ms']:.2f} +/- {r['gin_std_ms']:.2f} |")

    print("\n=== Zero-Shot Fraud Ring Detection (N=100, 30 unseen graphs/motif) ===")
    print("| Motif Variant | Exact 3-Cycle Recall | GIN ROC-AUC | GIN Recall @10% FPR | GIN Recall @5% FPR |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in motif_rows:
        print(
            f"| {r['mode']} | {r['exact_recall']*100:.1f}% | {r['gin_auc']:.3f} | "
            f"{r['gin_recall_10fpr']*100:.1f}% | {r['gin_recall_5fpr']*100:.1f}% |"
        )


if __name__ == "__main__":
    main()
