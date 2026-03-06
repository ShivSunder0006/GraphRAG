# 🕸️ Vectorless GraphRAG System

A production-grade **Vectorless Retrieval-Augmented Generation (GraphRAG)** system powered by **Google Gemini** and **NetworkX**. Unlike traditional RAG systems that rely on vector similarity embeddings, this project extracts an interactive **Knowledge Graph** from documents and employs graph traversal algorithms to reason over multi-hop relationships.

## 🌟 Resume-Strong Features
* **Graph-Based Retrieval (Vectorless RAG)**: Replaces standard vector search with Graph Traversal (BFS & Neighborhood Expansion) for context gathering, resulting in highly interpretable multi-hop logic.
* **Intelligent Entity & Relationship Extraction**: Utilizes Gemini's JSON structured output capabilities to parse raw text into structural `People`, `Organizations`, `Concepts`, and their contextual connections.
* **Interactive Data Visualization**: Dynamically constructs and renders the Knowledge Graph using `pyvis`, with visual highlighting of retrieved query subgraphs in real-time.
* **Modular Pipeline Architecture**: Codebase is separated into clear domains (Ingestion, Extraction, Graph Construction, Retrieval, UI) mimicking modern production ML design.
* **Gradio Web Interface**: Provides an intuitive UI for document upload (PDF, Text, Web URLs), graph querying, and real-time visualization of LLM reasoning traces.
* **Source Attribution**: Retains chunk lineage and source meta-data along the Knowledge Graph graph edges/nodes to ensure traceability of generated claims.

## 📂 Project Architecture

```
graph_rag/
│
├── ingestion/                  # Document parsing and chunking
│   ├── document_loader.py      # PDF, Web URL, TXT loaders
│   └── chunker.py              # Paragraph and sliding window text chunking
│
├── extraction/                 # Structured data extraction via LLMs
│   ├── entity_extractor.py     # Gemini structural prompt for entities
│   └── relationship_extractor.py # Gemini structural prompt for edges
│
├── graph/                      # Core Graph data structures
│   ├── graph_builder.py        # NetworkX construction logic
│   └── graph_store.py          # JSON serialization functionality
│
├── retrieval/                  # Query logic
│   ├── graph_retriever.py      # Top-K Node matching
│   └── traversal_algorithms.py # BFS and Centrality graph algorithms
│
├── llm/                        # External API wrappers
│   └── gemini_interface.py     # Standardized Gemini API interface
│
├── ui/ (Removed, UI integrated into app.py)
├── visualization/              # Data Visualization
│   └── graph_visualizer.py     # PyVis HTML generator
│
└── app.py                      # Application UI and deployment entry point
```

## ⚙️ Setup Instructions

### Prerequisites
* Python 3.10+
* Google Gemini API Key
* Conda or standard Python `venv`

### Installation

1. **Clone/Navigate to the Directory**
   ```bash
   cd graph_rag
   ```

2. **Create and Activate Environment**
   ```bash
   # Using conda
   conda create -n graphrag_env python=3.10
   conda activate graphrag_env
   
   # Or using pip & venv
   python -m venv venv
   source venv/bin/activate  # Mac/Linux
   venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Rename `.env.example` to `.env` and insert your Gemini API Key.
   ```
   GEMINI_API_KEY="your_actual_api_key_here"
   ```

## 🚀 Running the Application

Start the local server:
```bash
python app.py
```
This will launch a Gradio interface accessible in your browser (usually `http://127.0.0.1:7860`).

### Using the Interface
1. **Build Knowledge Graph**: Use the `Upload Document` box to upload a `.txt` or `.pdf` file, or provide a Web URL. Click `Build Graph from Source`. Wait for processing to complete. The interactive graph visualization will appear.
2. **Explore Graph**: Interact with the graph by hovering over nodes to see their relationships.
3. **Query System**: Switch to the **Ask a Question** text box. Enter a query strictly related to the documents you've ingested. 
4. **Evaluate Vectorless RAG Context**: Look at the `Retrieved Context` tab to see how the graph traversed the entity neighborhoods to gather reasoning.
5. **View Subgraph**: The Graph Viewer will re-render, actively highlighting the specific nodes traversed in bright orange!

## 🧪 Example Queries 
Assume you have loaded a document about "LangChain and LlamaIndex":
* *"How does LangChain relate to LLMs?"*
* *"What are the primary differences between LangChain and LlamaIndex?"*

Assume you uploaded a document about "GraphRAG vs Standard RAG":
* *"Why is vectorless Retrieval preferred here?"*
* *"What relationships does a Knowledge Graph capture that embeddings miss?"*

## 🧠 How Vectorless GraphRAG Works

Standard RAG systems encode text chunks into multi-dimensional vectors. When a user queries, it performs Cosine Similarity math to find the closest overlapping text. This misses *global context* and *multi-hop logic*.

**Our Vectorless Approach:**
1. **Extraction**: Gemini parses text into distinct entities (i.e. 'Artificial Intelligence') and relations (i.e. 'Artificial Intelligence' -> 'Powers' -> 'Large Language Models').
2. **Construction**: `NetworkX` stitches these nodes and edges together to form a literal global network.
3. **Traversal (RAG)**: When an entity like 'Artificial Intelligence' is queried, we don't look for semantic similarity. We grab that direct node from the graph, and traverse 2-3 hops out to grab highly deterministic relational structures.
4. **Generation**: We stream these exact relationships and node definitions directly to the LLM to write a final structured summary.
