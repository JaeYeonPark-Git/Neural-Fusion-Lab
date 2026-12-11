# Neural Fusion Lab: Financial Graph Isomorphism & Agentic Research Sandbox

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20GIN-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Prototype-blue?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Neo4j](https://img.shields.io/badge/Neo4j-GraphRAG-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Experimental research sandbox combining structural Graph ML (Rooted Subgraph GIN vs. exact isomorphism for financial fraud-ring detection) with Multi-Agent & GraphRAG prototyping.**

---

## 1. Benchmark: Structural Graph Isomorphism for Fraud-Ring Detection

In anti-money-laundering (AML) and circular-trading detection, classical **exact subgraph isomorphism** (e.g., VF2 matching a fixed 3-cycle `A -> B -> C -> A`) is exact when the motif matches verbatim, but brittle when fraudsters route funds through a shell intermediary (`A -> B -> C -> M -> A`) or split trades into reciprocal pairs (`A <-> B <-> C`).

Standard 1-WL node-level GNNs also struggle to count closed cycles in full transaction graphs. In `experiments/exp_01_graph_isomorphism/`, we implement and benchmark a **4-layer Directed Rooted Ego-Subgraph GIN** (tagging candidate root nodes inside their 2-hop directed ego-neighborhood with Jumping Knowledge readout):
- **Zero-leakage training**: The linear readout probe is fit **strictly on clean 3-cycles vs. baseline accounts** (224.9 ms fit time) and evaluated **zero-shot** on unseen graphs containing **Shell-4** and **Wash-Trade** obfuscated rings.
- **Zero-dependency reproducibility**: Runs end-to-end with `numpy` + `matplotlib` (with optional `networkx` VF2 and `torch` `nn.Module` support).

### Measured Results (`N = 100`, 30 unseen graphs per motif)

| Motif Variant | Exact 3-Cycle Recall | Rooted GIN ROC-AUC | GIN Recall @10% FPR | GIN Recall @5% FPR |
| :--- | :---: | :---: | :---: | :---: |
| **Clean 3-Cycle** (`A->B->C->A`) | **100.0%** | **0.998** | **100.0%** | **100.0%** |
| **Shell-4 Cycle** (`A->B->C->M->A`) | 13.3% | **0.996** | **100.0%** | **100.0%** |
| **Wash-Trade Ring** (`A<->B<->C`) | 4.4% | **0.999** | **100.0%** | **100.0%** |

### Runtime Scaling (20 unseen graphs per size)

| Network Size (`N`) | Exact 3-Cycle (ms) | Rooted Subgraph GIN (ms) |
| ---: | ---: | ---: |
| 20 | 0.05 +/- 0.00 | 1.28 +/- 0.04 |
| 50 | 0.11 +/- 0.01 | 3.19 +/- 0.05 |
| 100 | 0.22 +/- 0.01 | 6.42 +/- 0.15 |
| 200 | 0.45 +/- 0.02 | 12.97 +/- 0.28 |
| 500 | 1.19 +/- 0.03 | 32.94 +/- 0.52 |

![Graph Isomorphism Benchmark](assets/graph_isomorphism_benchmark.png)

![Shell-4 Fraud Ring Detection Example](assets/fraud_ring_detection.png)

---

## 2. Multi-Agent & GraphRAG Prototype Architecture (`modules/`)

Alongside the graph-isomorphism benchmark, `modules/` houses early-stage **LangGraph + VLM + Neo4j** multi-agent financial analysis prototypes (requiring external OpenAI & Neo4j credentials via `.env`):

```mermaid
flowchart LR
    U["Ticker / Query"] --> CA["ChartAgent<br/>(yfinance + VLM chart pattern JSON)"]
    CA --> KA["KnowledgeAgent<br/>(Neo4j GraphRAGEngine Cypher lookup)"]
    Q["QuantAgent<br/>(volatility, 1M return, MDD)"] -. "AgentState metrics" .-> SA
    KA --> SA["SupervisorAgent<br/>(CIO synthesis: BUY / SELL / HOLD)"]
```

- `modules/agents.py`: `AgentState`, `ChartAgent`, `QuantAgent`, `KnowledgeAgent`, `SupervisorAgent`.
- `modules/multimodal.py`: `VisionAnalyst` base64 chart encoding & structured JSON technical-analysis prompt.
- `modules/graph_rag.py`: `GraphRAGEngine` Neo4j Cypher query engine (`SUPPLIES_TO`, `COMPETES_WITH`).
- `modules/tools.py`: `MarketDataManager` wrapping `yfinance` history, SMA-20, and RSI-14.
- `modules/main.py`: `StateGraph` orchestration entry point.

---

## 3. Repository Structure

```text
Neural-Fusion-Lab/
├── assets/
│   ├── graph_isomorphism_benchmark.png
│   └── fraud_ring_detection.png
├── experiments/
│   └── exp_01_graph_isomorphism/
│       ├── __init__.py
│       ├── graph_utils.py       # Directed baseline DAG + fraud-ring injectors
│       ├── exact_matcher.py     # Exact 3-cycle detector (NetworkX VF2 / NumPy)
│       ├── neural_matcher.py    # 4-layer Directed Rooted GIN (+ optional PyTorch)
│       └── benchmark.py         # Reproducible scaling, zero-shot & chart runner
├── modules/                     # Multi-agent & GraphRAG prototype components
│   ├── agents.py
│   ├── graph_rag.py
│   ├── main.py
│   ├── multimodal.py
│   └── tools.py
├── config.yaml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 4. Quick Start

```bash
git clone https://github.com/JaeYeonPark-Git/Neural-Fusion-Lab.git
cd Neural-Fusion-Lab
pip install numpy matplotlib   # optional: networkx, torch

# Reproduce all benchmark tables and regenerate assets/*.png
python3 experiments/exp_01_graph_isomorphism/benchmark.py
```

---

## Maintainer & License

- **Jae Yeon Park** — M.S. in Mathematical Sciences (Financial Mathematics), UNIST
- Distributed under the [MIT License](LICENSE). *For research and educational purposes only; not financial advice.*
