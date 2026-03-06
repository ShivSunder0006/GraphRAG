import networkx as nx
from typing import List, Dict, Any, Tuple
from llm.gemini_interface import GeminiInterface
from extraction.entity_extractor import EntityExtractor
from retrieval.traversal_algorithms import TraversalAlgorithms

class GraphRetriever:
    """Retrieves relevant context from the Knowledge Graph based on a user query."""

    def __init__(self, llm: GeminiInterface, graph: nx.DiGraph):
        self.llm = llm
        self.graph = graph
        self.extractor = EntityExtractor(llm)

    def retrieve_context(self, query: str, max_depth: int = 2) -> Tuple[str, nx.DiGraph, List[str]]:
        """
        Executes the vectorless RAG flow:
        1. Extract entities from query
        2. Match graph nodes (exact or partial)
        3. Traverse neighborhood
        4. Format as text context
        """
        # Step 1: Extract entities from user query
        query_entities = self.extractor.extract(query)
        extracted_names = [e.get("name", "") for e in query_entities]
        
        # Step 2: Match graph nodes
        matched_nodes = self._find_matching_nodes(extracted_names)
        
        # Fallback: if no nodes match, get central nodes (broad context)
        if not matched_nodes and len(self.graph.nodes) > 0:
            matched_nodes = TraversalAlgorithms.get_central_nodes(self.graph, top_k=3)
            
        if not matched_nodes:
            return "No relevant context found in the Knowledge Graph.", nx.DiGraph(), extracted_names

        # Step 3: Traverse neighbors via BFS
        subgraph = TraversalAlgorithms.get_neighborhood(self.graph, matched_nodes, max_depth)

        # Step 4: Build textual context
        context_str = self._format_subgraph_context(subgraph)
        
        return context_str, subgraph, matched_nodes

    def _find_matching_nodes(self, query_entities: List[str]) -> List[str]:
        """Finds graph nodes that match the query entities (simple string matching)."""
        matched = []
        lower_graph_nodes = {node.lower(): node for node in self.graph.nodes}
        
        for entity in query_entities:
            ent_lower = entity.lower()
            # Exact match
            if ent_lower in lower_graph_nodes:
                matched.append(lower_graph_nodes[ent_lower])
            else:
                # Partial match (e.g., entity is a substring of node, or vice versa)
                for g_node_lower, g_node in lower_graph_nodes.items():
                    if ent_lower in g_node_lower or g_node_lower in ent_lower:
                        if g_node not in matched:
                            matched.append(g_node)
                            
        return matched

    def _format_subgraph_context(self, subgraph: nx.DiGraph) -> str:
        """Converts the retrieved subgraph into structured text for the prompt."""
        if len(subgraph.nodes) == 0:
            return ""
            
        lines = ["Retrieved Knowledge Graph Context:\n"]
        lines.append("Entities Summary:")
        for node in subgraph.nodes:
            node_type = subgraph.nodes[node].get("type", "Unknown")
            lines.append(f"- {node} ({node_type})")
            
        lines.append("\nRelationships:")
        for u, v, data in subgraph.edges(data=True):
            relations = data.get("relations", ["relates_to"])
            rel_str = ", ".join(relations)
            lines.append(f"- {u} --[{rel_str}]--> {v}")
            
        return "\n".join(lines)
