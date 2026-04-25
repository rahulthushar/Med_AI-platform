"""
RAG System Configuration and Constants
"""

# Embedding Model Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Efficient local model (~80MB)
EMBEDDING_DIMENSION = 384  # Output dimension of all-MiniLM-L6-v2

# RAG Directories
RAG_PDF_DIRECTORY = "backend/rag"
RAG_CACHE_DIRECTORY = "backend/rag/.cache"

# Chunking Configuration
CHUNK_SIZE = 500  # Characters per chunk for fallback chunking
CHUNK_OVERLAP = 100  # Character overlap between chunks

# Retrieval Configuration
DEFAULT_TOP_K = 3  # Default number of chunks to retrieve
MAX_TOP_K = 10  # Maximum chunks to retrieve
RERANK_CANDIDATE_K = 10  # FAISS candidates passed into the reranker
# Lightweight cross-encoder reranker
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_BATCH_SIZE = 16

# FAISS Configuration
# Flat index with L2 distance (accurate for small databases)
FAISS_INDEX_TYPE = "FlatL2"
FAISS_BATCH_SIZE = 32  # Batch size for encoding

# Context Formatting
CONTEXT_PREFIX = "📚 **Medical Context from Knowledge Base:**\n\n"
CONTEXT_SOURCE_FORMAT = "**Source {i}:**\n{chunk}\n\n"

# Semantic Chunking Patterns
SEMANTIC_PATTERNS = [
    r"(?i)^#+\s+.+$",  # Headers (# ## ###)
    r"(?i)^[A-Z][A-Z0-9\s\-]+:$",  # Drug names / Section labels
    r"(?i)^[A-Z][A-Z0-9\s]+$",  # All-caps headers
    r"(?i)^Drug:\s+(.+)$",  # Explicit drug markers
    r"(?i)^Medication:\s+(.+)$",  # Medication markers
]

# Minimum chunk size to be valid
MIN_CHUNK_SIZE = 50  # Characters

# Memory limits
# Maximum memory for FAISS index (~2GB, safe for 16GB RAM)
MAX_MEMORY_MB = 2048
