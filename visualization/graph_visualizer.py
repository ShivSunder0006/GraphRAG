from pyvis.network import Network
import networkx as nx
import os

class GraphVisualizer:
    """Renders the Knowledge Graph as an interactive HTML file."""

    @staticmethod
    def visualize(graph: nx.DiGraph, output_file: str = "graph_visualization.html", highlighted_nodes: list = None):
        """Builds an interactive graph visualization using PyVis."""
        
        # Initialize pyvis network
        netpos = Network(
            height="600px", 
            width="100%", 
            bgcolor="#ffffff", 
            font_color="black", 
            directed=True,
            notebook=False
        )
        
        # Add physics options for better layout
        netpos.force_atlas_2based(
            gravity=-50,
            central_gravity=0.01,
            spring_length=100,
            spring_strength=0.08,
            damping=0.4,
            overlap=0
        )
        
        highlighted_nodes = set(highlighted_nodes) if highlighted_nodes else set()

        for node in graph.nodes:
            node_type = graph.nodes[node].get("type", "Unknown")
            
            # Styling based on state (highlighted vs normal)
            if node in highlighted_nodes:
                color = "#ff9900" 
                size = 25
            elif node_type == "Person":
                color = "#99ccff"
                size = 15
            elif node_type == "Organization":
                color = "#ff99cc"
                size = 15
            else:
                color = "#cccccc"
                size = 10
                
            title = f"Type: {node_type}\nSources: {len(graph.nodes[node].get('sources', []))}"
            netpos.add_node(node, label=node, title=title, color=color, size=size)

        for u, v, data in graph.edges(data=True):
            relations = data.get("relations", ["relates_to"])
            # Format list to string if multiple, or simple string if one
            if isinstance(relations, list) or isinstance(relations, set):
                label = ", ".join(relations)
            else:
                label = relations
                
            # Highlight edge if both nodes are highlighted
            if u in highlighted_nodes and v in highlighted_nodes:
                color = "#ff9900"
                width = 2
            else:
                color = "#999999"
                width = 1
                
            netpos.add_edge(u, v, title=label, label=label, color=color, width=width)

        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        netpos.write_html(output_file)
        return output_file
