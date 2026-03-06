import networkx as nx
import json
import os

class GraphStore:
    """Handles saving and loading the NetworkX graph."""
    
    @staticmethod
    def save_graph(graph: nx.DiGraph, filepath: str = "knowledge_graph.json"):
        """Saves the graph to a JSON file."""
        # Convert sets to lists for JSON serialization
        data = nx.node_link_data(graph)
        
        # Pre-process sets to lists
        for node in data.get('nodes', []):
            if 'sources' in node and isinstance(node['sources'], set):
                node['sources'] = list(node['sources'])
            if 'chunk_ids' in node and isinstance(node['chunk_ids'], set):
                node['chunk_ids'] = list(node['chunk_ids'])
                
        for edge in data.get('links', []):
            if 'relations' in edge and isinstance(edge['relations'], set):
                edge['relations'] = list(edge['relations'])
            if 'sources' in edge and isinstance(edge['sources'], set):
                edge['sources'] = list(edge['sources'])
            if 'chunk_ids' in edge and isinstance(edge['chunk_ids'], set):
                edge['chunk_ids'] = list(edge['chunk_ids'])
                
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_graph(filepath: str = "knowledge_graph.json") -> nx.DiGraph:
        """Loads the graph from a JSON file."""
        if not os.path.exists(filepath):
            return nx.DiGraph()
            
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Convert lists back to sets for internal graph operations
        for node in data.get('nodes', []):
            if 'sources' in node and isinstance(node['sources'], list):
                node['sources'] = set(node['sources'])
            if 'chunk_ids' in node and isinstance(node['chunk_ids'], list):
                node['chunk_ids'] = set(node['chunk_ids'])
                
        for edge in data.get('links', []):
            if 'relations' in edge and isinstance(edge['relations'], list):
                edge['relations'] = set(edge['relations'])
            if 'sources' in edge and isinstance(edge['sources'], list):
                edge['sources'] = set(edge['sources'])
            if 'chunk_ids' in edge and isinstance(edge['chunk_ids'], list):
                edge['chunk_ids'] = set(edge['chunk_ids'])
                
        return nx.node_link_graph(data)
