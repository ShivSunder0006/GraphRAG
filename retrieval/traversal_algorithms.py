import networkx as nx
from typing import List, Set, Dict, Any

class TraversalAlgorithms:
    """Implementations of graph traversal algorithms for retrieval."""

    @staticmethod
    def get_neighborhood(graph: nx.DiGraph, start_nodes: List[str], max_depth: int = 2) -> nx.DiGraph:
        """
        Extracts a subgraph around the start_nodes up to max_depth hops.
        Useful for building a context subgraph for RAG.
        """
        visited = set()
        queue = [(node, 0) for node in start_nodes if graph.has_node(node)]
        subgraph_nodes = set()

        while queue:
            current_node, depth = queue.pop(0)

            if current_node not in visited and depth <= max_depth:
                visited.add(current_node)
                subgraph_nodes.add(current_node)

                if depth < max_depth:
                    # Traversal considers both incoming and outgoing edges for comprehensive context
                    for neighbor in graph.successors(current_node):
                        if neighbor not in visited:
                            queue.append((neighbor, depth + 1))
                    
                    for neighbor in graph.predecessors(current_node):
                        if neighbor not in visited:
                            queue.append((neighbor, depth + 1))

        return graph.subgraph(subgraph_nodes)

    @staticmethod
    def get_central_nodes(graph: nx.DiGraph, top_k: int = 5) -> List[str]:
        """Returns the most central nodes (PageRank) to act as key concepts."""
        if len(graph.nodes) == 0:
            return []
            
        try:
            pagerank = nx.pagerank(graph)
            sorted_nodes = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
            return [node for node, score in sorted_nodes[:top_k]]
        except Exception:
            # Fallback to degree centrality if pagerank fails to converge
            degree = nx.degree_centrality(graph)
            sorted_nodes = sorted(degree.items(), key=lambda x: x[1], reverse=True)
            return [node for node, score in sorted_nodes[:top_k]]
