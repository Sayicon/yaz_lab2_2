"""Açıklanabilirlik — görselleştirme: state diagram + transition heatmap + trace timeline.

- `plot_transition_heatmap`: top-N state × top-N state geçiş olasılığı heatmap'i.
- `plot_state_diagram`: networkx ile state grafiği (top-N en yoğun state).
- `plot_trace_timeline`: sample bazlı karar + log-prob timeline (opsiyonel).

top-N = 20 default (fazla state olduğunda okunabilirlik için kısıtlanır).
Bkz. AGENTS.md FAZ 4 B, docs/kritik-tasarim-kararlari.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from src.automata.classifier import AutomatonClassifier


def _top_states(clf: AutomatonClassifier, n: int) -> list:
    """Toplam çıkış geçişine göre en yoğun n state."""
    totals = {s: sum(clf.transition_matrix.counts.get(s, {}).values()) for s in clf.known_patterns_}
    return sorted(totals, key=lambda s: totals[s], reverse=True)[:n]


def plot_transition_heatmap(
    clf: AutomatonClassifier,
    top_n: int = 20,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Top-N × Top-N transition probability heatmap."""
    states = _top_states(clf, top_n)
    mat = np.array([
        [clf.transition_matrix.transition_prob(s_from, s_to) for s_to in states]
        for s_from in states
    ])
    fig, ax = plt.subplots(figsize=(max(6, len(states) * 0.5), max(5, len(states) * 0.45)))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(states)))
    ax.set_yticks(range(len(states)))
    ax.set_xticklabels(states, rotation=90, fontsize=7)
    ax.set_yticklabels(states, fontsize=7)
    ax.set_xlabel("To state")
    ax.set_ylabel("From state")
    ax.set_title(f"Transition probability heatmap (top {len(states)} states)")
    fig.colorbar(im, ax=ax, label="P(s_i → s_j)")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_state_diagram(
    clf: AutomatonClassifier,
    top_n: int = 20,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """networkx ile top-N state diagram (kenar kalınlığı = geçiş olasılığı)."""
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("plot_state_diagram için networkx kurulu olmalı.")

    states = _top_states(clf, top_n)
    state_set = set(states)
    G = nx.DiGraph()
    G.add_nodes_from(states)

    edges, weights = [], []
    for s_from in states:
        for s_to, cnt in clf.transition_matrix.counts.get(s_from, {}).items():
            if s_to in state_set and cnt > 0:
                p = clf.transition_matrix.transition_prob(s_from, s_to)
                G.add_edge(s_from, s_to, weight=p)
                edges.append((s_from, s_to))
                weights.append(p)

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42, k=1.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=300, node_color="steelblue", alpha=0.8)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="white")
    if edges:
        w_arr = np.array(weights)
        widths = 0.5 + 3.0 * (w_arr - w_arr.min()) / (w_arr.max() - w_arr.min() + 1e-9)
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=widths.tolist(),
                               ax=ax, arrows=True, arrowsize=10,
                               edge_color="gray", alpha=0.6)
    ax.set_title(f"State diagram (top {len(states)} states)")
    ax.axis("off")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_trace_timeline(
    records: list,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Sample bazlı log-prob + anomali kararı timeline grafiği."""
    steps = [r["time_step"] for r in records]
    log_probs = [r["log_probability"] for r in records]
    decisions = [r["decision"] for r in records]

    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(steps, log_probs, color="steelblue", linewidth=0.8)
    axes[0].set_ylabel("log probability")
    axes[0].set_title("Automaton decision trace")

    axes[1].fill_between(steps, decisions, step="post", alpha=0.6, color="tomato", label="anomaly")
    axes[1].set_ylabel("decision (0/1)")
    axes[1].set_xlabel("time step")
    axes[1].set_ylim(-0.1, 1.3)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
