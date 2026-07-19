"""
Optional visualization of graph traversal paths. Kept fully decoupled
from the query engine — production API paths never import matplotlib.
"""
from __future__ import annotations

from typing import List

import networkx as nx

from .logging_config import get_logger

logger = get_logger(__name__)


class Visualizer:
    @staticmethod
    def visualize_traversal(graph: nx.Graph, traversal_path: List[int]) -> None:
        try:
            import matplotlib.patches as patches
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed; skipping visualization")
            return

        if not traversal_path:
            logger.info("Empty traversal path; nothing to visualize")
            return

        traversal_graph = nx.Graph()
        for node in graph.nodes():
            traversal_graph.add_node(node)
        for u, v, data in graph.edges(data=True):
            traversal_graph.add_edge(u, v, **data)

        fig, ax = plt.subplots(figsize=(16, 12))
        pos = nx.spring_layout(traversal_graph, k=1, iterations=50)

        edges = traversal_graph.edges()
        edge_weights = [traversal_graph[u][v].get("weight", 0.5) for u, v in edges]
        nx.draw_networkx_edges(
            traversal_graph, pos, edgelist=edges, edge_color=edge_weights,
            edge_cmap=plt.cm.Blues, width=2, ax=ax,
        )
        nx.draw_networkx_nodes(traversal_graph, pos, node_color="lightblue", node_size=3000, ax=ax)

        for i in range(len(traversal_path) - 1):
            start_pos = pos[traversal_path[i]]
            end_pos = pos[traversal_path[i + 1]]
            arrow = patches.FancyArrowPatch(
                start_pos, end_pos, connectionstyle="arc3,rad=0.3", color="red",
                arrowstyle="->", mutation_scale=20, linestyle="--", linewidth=2, zorder=4,
            )
            ax.add_patch(arrow)

        labels = {}
        for i, node in enumerate(traversal_path):
            concepts = graph.nodes[node].get("concepts", [])
            labels[node] = f"{i + 1}. {concepts[0] if concepts else ''}"
        for node in traversal_graph.nodes():
            if node not in labels:
                concepts = graph.nodes[node].get("concepts", [])
                labels[node] = concepts[0] if concepts else ""

        nx.draw_networkx_labels(traversal_graph, pos, labels, font_size=8, font_weight="bold", ax=ax)
        nx.draw_networkx_nodes(
            traversal_graph, pos, nodelist=[traversal_path[0]], node_color="lightgreen", node_size=3000, ax=ax
        )
        nx.draw_networkx_nodes(
            traversal_graph, pos, nodelist=[traversal_path[-1]], node_color="lightcoral", node_size=3000, ax=ax
        )

        ax.set_title("Graph Traversal Flow")
        ax.axis("off")
        plt.tight_layout()
        plt.show()
