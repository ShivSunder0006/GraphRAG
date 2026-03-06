import os
import gradio as gr
from dotenv import load_dotenv
import networkx as nx

# Components
from ingestion.document_loader import DocumentLoader
from ingestion.chunker import TextChunker
from llm.gemini_interface import GeminiInterface
from extraction.entity_extractor import EntityExtractor
from extraction.relationship_extractor import RelationshipExtractor
from graph.graph_builder import GraphBuilder
from graph.graph_store import GraphStore
from retrieval.graph_retriever import GraphRetriever
from visualization.graph_visualizer import GraphVisualizer

# Load API key configuration
load_dotenv()

# Global State Management for the App
class AppState:
    def __init__(self):
        self.llm = GeminiInterface()
        self.entity_extractor = EntityExtractor(self.llm)
        self.rel_extractor = RelationshipExtractor(self.llm)
        self.graph_builder = GraphBuilder()
        self.chunker = TextChunker(chunk_size=1000, overlap=200)
        self.graph_file = "data/knowledge_graph.json"
        
        # Load existing graph if available
        existing_graph = GraphStore.load_graph(self.graph_file)
        if len(existing_graph.nodes) > 0:
            self.graph_builder.graph = existing_graph

app_state = AppState()

def process_document(file_obj, url: str):
    """Processes uploaded file or URL, builds knowledge graph, and saves it."""
    try:
        source_name = "Unknown"
        text = ""
        
        if file_obj is not None:
            source_name = os.path.basename(file_obj.name)
            text = DocumentLoader.load_document(file_obj.name)
        elif url:
            source_name = url
            text = DocumentLoader.load_document(url)
        else:
            return "Please provide a file or URL.", None

        if not text:
            return f"Failed to extract text from {source_name}", None

        print(f"Loaded {source_name}. Length: {len(text)} chars.")
        
        # Chunk the text
        chunks = app_state.chunker.chunk_by_paragraphs(text)
        print(f"Created {len(chunks)} chunks.")

        # Process each chunk iteratively
        for i, chunk in enumerate(chunks):
            # Extract
            entities = app_state.entity_extractor.extract(chunk)
            if entities:
                relationships = app_state.rel_extractor.extract(chunk, entities)
                
                # Build graph
                chunk_id = f"{source_name}_chunk_{i}"
                app_state.graph_builder.add_document_data(entities, relationships, chunk_id, source_name)
        
        # Save updated graph
        GraphStore.save_graph(app_state.graph_builder.get_graph(), app_state.graph_file)
        
        # Generate Visualization
        vis_file = "data/graph_viz.html"
        GraphVisualizer.visualize(app_state.graph_builder.get_graph(), output_file=vis_file)
        
        html_content = ""
        if os.path.exists(vis_file):
            with open(vis_file, 'r', encoding='utf-8') as f:
                html_content = f.read()

        status = f"Successfully processed {source_name}. Graph now has {len(app_state.graph_builder.get_graph().nodes)} nodes."
        
        html_output = f'<iframe srcdoc="{html_content.replace('"', '&quot;')}" width="100%" height="600px" style="border:none;"></iframe>'
        
        return status, html_output
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error processing document: {str(e)}", None

def load_saved_graph():
    """Loads existing graph from file."""
    graph = GraphStore.load_graph(app_state.graph_file)
    if len(graph.nodes) > 0:
        app_state.graph_builder.graph = graph
        vis_file = "data/graph_viz.html"
        GraphVisualizer.visualize(graph, output_file=vis_file)
        
        html_content = ""
        if os.path.exists(vis_file):
            with open(vis_file, 'r', encoding='utf-8') as f:
                html_content = f.read()
                
        html_output = f'<iframe srcdoc="{html_content.replace('"', '&quot;')}" width="100%" height="600px" style="border:none;"></iframe>'
        return f"Loaded graph with {len(graph.nodes)} nodes.", html_output
    
    return "No saved graph found.", None


def answer_query(query: str):
    """Executes GraphRAG retrieval and generates an answer."""
    if not query:
        return "Please enter a question.", "", "", None

    graph = app_state.graph_builder.get_graph()
    if len(graph.nodes) == 0:
        return "Knowledge Graph is empty. Please build it first.", "", "", None

    retriever = GraphRetriever(app_state.llm, graph)
    
    # 1. Retrieve Graph Context
    context_str, subgraph, matched_nodes = retriever.retrieve_context(query)
    
    # 2. Generate final answer utilizing context
    prompt = f"""
    You are an AI assistant answering questions based strictly on the provided Knowledge Graph context.
    
    Use the Relationships and Entities listed in the context to construct a comprehensive answer.
    If the answer cannot be found in the context, say "I don't have enough information based on the current Knowledge Graph context."
    Include source references or reasoning derived from relationships where appropriate.
    
    Question: {query}
    
    {context_str}
    """
    
    answer = app_state.llm.generate(prompt)
    
    # 3. Highlight retrieved context in visualization
    vis_file = "data/subgraph_viz.html"
    GraphVisualizer.visualize(graph, output_file=vis_file, highlighted_nodes=matched_nodes)
    
    html_content = ""
    if os.path.exists(vis_file):
        with open(vis_file, 'r', encoding='utf-8') as f:
            html_content = f.read()
    
    html_output = f'<iframe srcdoc="{html_content.replace('"', '&quot;')}" width="100%" height="600px" style="border:none;"></iframe>'
    
    tracked_str = f"**Entities matched from query:** \n{', '.join(matched_nodes)}" if matched_nodes else "**No direct entity match found.**"
    
    return answer, context_str, tracked_str, html_output


def create_ui():
    """Builds and returns the Gradio interface."""
    with gr.Blocks(title="Vectorless GraphRAG", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🕸️ Vectorless GraphRAG
            Upload documents to build a Knowledge Graph. Ask questions to retrieve multi-hop context 
            without relying on vector embeddings and get an LLM generated answer.
            """
        )

        with gr.Row():
            # Left Column: Upload and Query
            with gr.Column(scale=1):
                gr.Markdown("### 1. Build Knowledge Graph")
                file_input = gr.File(label="Upload Document (TXT/PDF)", file_types=[".txt", ".pdf"])
                url_input = gr.Textbox(placeholder="Or enter a Web URL...", label="Web URL")
                process_btn = gr.Button("Build Graph from Source", variant="primary")
                process_status = gr.Textbox(label="Status", interactive=False)
                
                # Load existing graph button
                load_graph_btn = gr.Button("Load Existing Graph", variant="secondary")
                
                gr.Markdown("### 2. Query the Graph")
                query_input = gr.Textbox(placeholder="What do you want to know about the document?", label="Ask a Question")
                ask_btn = gr.Button("Submit Query", variant="primary")
            
            # Right Column: Results & Visualization
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("Answer"):
                        answer_output = gr.Markdown()
                    with gr.TabItem("Retrieved Context (Vectorless RAG)"):
                        context_output = gr.Textbox(label="Graph Subgraph Context Passed to LLM", lines=15)
                        tracked_entities = gr.Markdown()
                    with gr.TabItem("Graph Visualization"):
                        html_viewer = gr.HTML(label="Knowledge Graph Viewer")

        # Event handlers
        process_btn.click(
            fn=process_document,
            inputs=[file_input, url_input],
            outputs=[process_status, html_viewer]
        )
        
        load_graph_btn.click(
            fn=load_saved_graph,
            inputs=[],
            outputs=[process_status, html_viewer]
        )

        ask_btn.click(
            fn=answer_query,
            inputs=[query_input],
            outputs=[answer_output, context_output, tracked_entities, html_viewer]
        )

    return demo


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    ui = create_ui()
    ui.launch(share=False)
