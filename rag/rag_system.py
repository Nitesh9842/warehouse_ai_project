"""
RAG System — Retrieval-Augmented Generation for Warehouse Queries
=================================================================
This module builds a simple RAG pipeline:
    1. Load text documents from the docs/ folder
    2. Split documents into smaller chunks
    3. Create embeddings using Sentence-Transformers
    4. Store embeddings in a FAISS vector index
    5. Retrieve relevant text chunks for user queries

No external LLM API is required — the system retrieves relevant
document chunks as answers (pure retrieval, no generation).

Usage:
    python rag_system.py

    # Or use from another script:
    from rag_system import RAGSystem
    rag = RAGSystem()
    answer = rag.query("How to handle fragile items?")
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(SCRIPT_DIR, "docs")

# Chunking parameters
CHUNK_SIZE = 500         # Maximum characters per chunk
CHUNK_OVERLAP = 50       # Overlap between consecutive chunks

# Embedding model (runs locally, no API key needed)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Number of top results to retrieve
TOP_K = 3


# ---------------------------------------------------------------------------
# RAG System Class
# ---------------------------------------------------------------------------
class RAGSystem:
    """
    A simple Retrieval-Augmented Generation system for warehouse queries.

    Workflow:
        1. Load .txt files from docs/ folder
        2. Split into chunks using LangChain text splitter
        3. Embed chunks using Sentence-Transformers
        4. Index embeddings in FAISS for fast similarity search
        5. For each query, embed the query and find top-k similar chunks
    """

    def __init__(self, docs_dir=None, embedding_model=None):
        """
        Initialize the RAG system.

        Args:
            docs_dir (str): Path to the documents directory.
            embedding_model (str): Name of the sentence-transformer model.
        """
        self.docs_dir = docs_dir or DOCS_DIR
        self.embedding_model_name = embedding_model or EMBEDDING_MODEL
        self.vectorstore = None
        self.documents = []
        self.chunks = []

        # Build the pipeline
        self._load_documents()
        self._split_into_chunks()
        self._create_vectorstore()

    # ----- Step 1: Load Documents -----
    def _load_documents(self):
        """Load all .txt files from the docs directory."""
        print(f"[RAG] Loading documents from: {self.docs_dir}")

        if not os.path.isdir(self.docs_dir):
            print(f"[ERROR] Documents directory not found: {self.docs_dir}")
            return

        for filename in sorted(os.listdir(self.docs_dir)):
            if not filename.endswith('.txt'):
                continue

            filepath = os.path.join(self.docs_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            self.documents.append({
                'filename': filename,
                'content': content
            })
            print(f"  Loaded: {filename} ({len(content)} chars)")

        print(f"[RAG] Total documents loaded: {len(self.documents)}")

    # ----- Step 2: Split into Chunks -----
    def _split_into_chunks(self):
        """Split documents into smaller chunks for better retrieval."""
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        print(f"\n[RAG] Splitting documents into chunks...")
        print(f"  Chunk size: {CHUNK_SIZE} chars, overlap: {CHUNK_OVERLAP} chars")

        # Create text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        all_texts = []
        all_metadatas = []

        for doc in self.documents:
            # Split document content into chunks
            chunks = text_splitter.split_text(doc['content'])

            for i, chunk in enumerate(chunks):
                all_texts.append(chunk)
                all_metadatas.append({
                    'source': doc['filename'],
                    'chunk_index': i
                })

        self.chunks = list(zip(all_texts, all_metadatas))
        print(f"[RAG] Total chunks created: {len(self.chunks)}")

        # Show a sample chunk
        if self.chunks:
            sample = self.chunks[0]
            print(f"\n  Sample chunk (from {sample[1]['source']}):")
            print(f"  \"{sample[0][:100]}...\"")

    # ----- Step 3: Create Vector Store -----
    def _create_vectorstore(self):
        """Create FAISS vector store with sentence-transformer embeddings."""
        from langchain_community.vectorstores.faiss import FAISS
        from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings

        print(f"\n[RAG] Creating embeddings with model: {self.embedding_model_name}")
        print("  (This may take a moment on first run to download the model...)")

        # Create embedding model
        embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={'device': 'cpu'}
        )

        # Separate texts and metadatas
        texts = [chunk[0] for chunk in self.chunks]
        metadatas = [chunk[1] for chunk in self.chunks]

        if not texts:
            print("[ERROR] No text chunks to index!")
            return

        # Create FAISS vector store
        self.vectorstore = FAISS.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas
        )

        print(f"[RAG] FAISS vector store created with {len(texts)} vectors.")

    # ----- Step 4: Query the System -----
    def query(self, question, top_k=None):
        """
        Query the RAG system with a natural language question.

        Args:
            question (str): The user's question.
            top_k (int): Number of top results to retrieve.

        Returns:
            answer (str): Combined text from the most relevant chunks.
            sources (list): List of source filenames.
        """
        if self.vectorstore is None:
            return "Error: Vector store not initialized.", []

        k = top_k or TOP_K

        # Search for similar chunks
        results = self.vectorstore.similarity_search_with_score(question, k=k)

        if not results:
            return "No relevant information found.", []

        # Combine the retrieved chunks into an answer
        answer_parts = []
        sources = set()

        for doc, score in results:
            answer_parts.append(doc.page_content)
            source = doc.metadata.get('source', 'unknown')
            sources.add(source)

        # Join chunks with separators
        answer = "\n\n---\n\n".join(answer_parts)
        return answer, list(sources)

    # ----- Pretty Print Query Results -----
    def print_query(self, question, top_k=None):
        """
        Query and print the results in a formatted way.

        Args:
            question (str): The user's question.
            top_k (int): Number of results to show.
        """
        print(f"\n{'='*60}")
        print(f"  QUERY: {question}")
        print(f"{'='*60}")

        answer, sources = self.query(question, top_k)

        print(f"\n  ANSWER:")
        print(f"  {'-'*56}")
        # Print answer with indentation
        for line in answer.split('\n'):
            print(f"  {line}")

        print(f"\n  SOURCES: {', '.join(sources)}")
        print(f"{'='*60}")

        return answer, sources


# ---------------------------------------------------------------------------
# Main: Demo with example queries
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  WAREHOUSE RAG SYSTEM — Knowledge Retrieval")
    print("=" * 60)

    # Initialize the RAG system
    rag = RAGSystem()

    # ----- Example Queries -----
    print("\n\n" + "#" * 60)
    print("  RUNNING EXAMPLE QUERIES")
    print("#" * 60)

    # Query 1: Fragile item handling
    rag.print_query("How should I handle fragile glass items in the warehouse?")

    # Query 2: Heavy item gripper settings
    rag.print_query("What gripper force should be used for heavy metal items?")

    # Query 3: Hazardous material spill
    rag.print_query("What is the emergency procedure for a hazardous material spill?")

    # Query 4: Warehouse safety zones
    rag.print_query("What are the different zones in the warehouse?")

    # Query 5: Robot speed limits
    rag.print_query("What is the maximum speed for robots carrying items?")

    print("\n[INFO] RAG system demo complete!")
