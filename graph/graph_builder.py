import networkx as nx
from typing import List, Dict, Any

class GraphBuilder:
    """Constructs a Knowledge Graph from entities and relationships."""

    def __init__(self):
        self.graph = nx.DiGraph()

    def add_document_data(self, entities: List[Dict[str, str]], relationships: List[Dict[str, str]], chunk_id: str, source: str):
        """Adds entities and relationships from a document chunk to the graph."""
        
        # Add entities as nodes
        for entity in entities:
            node_id = entity.get("name", "").strip()
            if not node_id:
                continue
                
            node_type = entity.get("type", "Unknown")
            
            if self.graph.has_node(node_id):
                # Update existing node metadata if needed
                # (e.g., track multiple occurrences/chunks)
                sources = self.graph.nodes[node_id].get("sources", set())
                sources.add(source)
                self.graph.nodes[node_id]["sources"] = sources
            else:
                self.graph.add_node(
                    node_id, 
                    type=node_type, 
                    sources={source},
                    chunk_ids={chunk_id}
                )

        # Add relationships as edges
        for rel in relationships:
            source_node = rel.get("source", "").strip()
            target_node = rel.get("target", "").strip()
            relation_type = rel.get("relation", "relates_to").strip()
            
            if not source_node or not target_node:
                continue

            # Ensure nodes exist (sometimes LLM hallucinates relations for unextracted entities)
            if not self.graph.has_node(source_node):
                self.graph.add_node(source_node, type="Unknown", sources={source}, chunk_ids={chunk_id})
            if not self.graph.has_node(target_node):
                self.graph.add_node(target_node, type="Unknown", sources={source}, chunk_ids={chunk_id})

            if self.graph.has_edge(source_node, target_node):
                # Aggregate relationships if already exists
                existing_relations = self.graph.edges[source_node, target_node].get("relations", set())
                existing_relations.add(relation_type)
                self.graph.edges[source_node, target_node]["relations"] = existing_relations
            else:
                self.graph.add_edge(
                    source_node, 
                    target_node, 
                    relations={relation_type},
                    sources={source},
                    chunk_ids={chunk_id}
                )

    def get_graph(self) -> nx.DiGraph:
        """Returns the constructed NetworkX graph."""
        return self.graph
