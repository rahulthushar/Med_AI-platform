"""
Medical RAG System with Semantic Chunking
Uses: all-MiniLM-L6-v2 embeddings + FAISS indexing
Optimized for local inference on 16GB RAM
"""

import os
import pickle
import re
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

# PDF processing
from PyPDF2 import PdfReader

# Embeddings & Indexing
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

try:
    from rag_config import (
        DEFAULT_TOP_K,
        MAX_TOP_K,
        RERANK_BATCH_SIZE,
        RERANK_CANDIDATE_K,
        RERANKER_MODEL,
    )
except ImportError:
    from .rag_config import (
        DEFAULT_TOP_K,
        MAX_TOP_K,
        RERANK_BATCH_SIZE,
        RERANK_CANDIDATE_K,
        RERANKER_MODEL,
    )

# Logging
import logging

logger = logging.getLogger(__name__)


class MedicalRAGSystem:
    """
    RAG system for medical documents with semantic chunking.

    Features:
    - Semantic chunking by drug names and logical sections
    - Local embeddings with all-MiniLM-L6-v2
    - FAISS indexing for fast retrieval
    - Memory-efficient design
    """

    def __init__(
        self,
        pdf_dir: str = None,
        model_name: str = "all-MiniLM-L6-v2",
        cache_dir: str = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        rerank_candidate_k: int = RERANK_CANDIDATE_K,
        reranker_model_name: str = RERANKER_MODEL,
    ):
        """
        Initialize the RAG system.

        Args:
            pdf_dir: Directory containing PDFs (defaults to backend/rag)
            model_name: Sentence transformer model
            cache_dir: Cache directory for index and model (defaults to pdf_dir/.cache)
            chunk_size: Characters per chunk (for fallback)
            chunk_overlap: Overlap between chunks
        """
        # Always work with absolute paths to avoid glob() issues
        backend_dir = Path(__file__).parent
        project_dir = backend_dir.parent

        # Resolve pdf_dir
        if pdf_dir is None:
            self.pdf_dir = backend_dir / "rag"
        else:
            pdf_path = Path(pdf_dir)
            if not pdf_path.is_absolute():
                if (backend_dir / pdf_dir).exists():
                    self.pdf_dir = backend_dir / pdf_dir
                elif (project_dir / pdf_dir).exists():
                    self.pdf_dir = project_dir / pdf_dir
                else:
                    self.pdf_dir = pdf_path.absolute()
            else:
                self.pdf_dir = pdf_path

        # Resolve cache_dir
        if cache_dir is None:
            self.cache_dir = self.pdf_dir / ".cache"
        else:
            cache_path = Path(cache_dir)
            if not cache_path.is_absolute():
                if (backend_dir / cache_dir).exists():
                    self.cache_dir = backend_dir / cache_dir
                elif (project_dir / cache_dir).exists():
                    self.cache_dir = project_dir / cache_dir
                else:
                    self.cache_dir = cache_path.absolute()
            else:
                self.cache_dir = cache_path

        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.rerank_candidate_k = rerank_candidate_k
        self.reranker_model_name = reranker_model_name
        self.rerank_batch_size = RERANK_BATCH_SIZE

        # Local directory where the sentence-transformer model is persisted
        # after the first download.  Sub-folder name is sanitised so it is
        # safe on all OSes (slashes → underscores).
        self._local_model_dir = self.cache_dir / \
            "model" / model_name.replace("/", "_")

        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.model = None
        self.reranker = None
        self.faiss_index = None
        self.chunks: List[str] = []
        self.chunk_metadata: List[dict] = []

        self._initialized = False

    # ------------------------------------------------------------------
    # Model loading helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the sentence-transformer model.

        • If a local copy exists in the cache, load from disk — **no network
          call required**.
        • Otherwise download once from HuggingFace Hub and save locally so
          every subsequent run is fully offline.
        """
        if self._local_model_dir.exists():
            logger.info(
                f"Loading model from local cache: {self._local_model_dir}")
            self.model = SentenceTransformer(str(self._local_model_dir))
        else:
            logger.info(
                f"Downloading model '{self.model_name}' from HuggingFace Hub…")
            self.model = SentenceTransformer(self.model_name)
            # Persist so future runs skip the download entirely
            self._local_model_dir.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self._local_model_dir))
            logger.info(f"Model saved to {self._local_model_dir}")

    def _load_reranker(self) -> Optional[CrossEncoder]:
        """Load the cross-encoder reranker lazily."""
        if self.reranker is not None:
            return self.reranker

        try:
            logger.info(
                f"Loading reranker model '{self.reranker_model_name}'…")
            self.reranker = CrossEncoder(self.reranker_model_name)
            return self.reranker
        except Exception as e:
            logger.warning(
                f"Reranker unavailable, falling back to FAISS order: {str(e)}")
            self.reranker = None
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self) -> bool:
        """Load or create RAG index."""
        try:
            logger.info("Initializing RAG System…")

            if self._load_cached_index():
                logger.info("✅ Loaded cached RAG index")
                return True

            # Load embedding model (download once, cache forever)
            self._load_model()

            # Load and process PDFs
            logger.info("Processing PDFs…")
            self._load_pdfs()

            if not self.chunks:
                logger.warning("No chunks created from PDFs")
                return False

            logger.info(f"Creating FAISS index for {len(self.chunks)} chunks…")
            self._create_faiss_index()

            self._save_cached_index()

            self._initialized = True
            logger.info(
                f"✅ RAG System initialized with {len(self.chunks)} chunks")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize RAG: {str(e)}")
            return False

    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        """
        Retrieve top-k most relevant chunks for a query.

        Args:
            query: The user query
            top_k: Number of chunks to retrieve

        Returns:
            List of relevant chunks
        """
        if not self._initialized:
            logger.warning("RAG system not initialized")
            return []

        try:
            available_chunks = len(self.chunks)
            top_k = max(1, min(top_k, MAX_TOP_K, available_chunks))
            candidate_k = max(top_k, min(
                self.rerank_candidate_k, available_chunks))

            query_embedding = self.model.encode([query], convert_to_numpy=True)

            distances, indices = self.faiss_index.search(
                query_embedding.astype(np.float32),
                candidate_k,
            )

            candidates: List[Tuple[int, str, float]] = []
            for rank, idx in enumerate(indices[0]):
                if 0 <= idx < len(self.chunks):
                    candidates.append(
                        (idx, self.chunks[idx], float(distances[0][rank])))

            if not candidates:
                return []

            reranker = self._load_reranker()
            if reranker is None or len(candidates) == 1:
                return [chunk for _, chunk, _ in candidates[:top_k]]

            pairs = [(query, chunk) for _, chunk, _ in candidates]
            scores = reranker.predict(
                pairs,
                batch_size=self.rerank_batch_size,
                show_progress_bar=False,
            )

            scores = np.atleast_1d(scores)
            ranked_candidates = sorted(
                zip(candidates, scores),
                key=lambda item: (-float(item[1]), item[0][2], item[0][0]),
            )

            results = [chunk for (_, chunk, _), _ in ranked_candidates[:top_k]]

            logger.debug(
                f"Retrieved {len(results)} chunks for query: {query[:50]}… (candidates={len(candidates)})")
            return results

        except Exception as e:
            logger.error(f"Error retrieving chunks: {str(e)}")
            return []

    def get_status(self) -> dict:
        """Get RAG system status."""
        return {
            "initialized": self._initialized,
            "chunks_count": len(self.chunks),
            "model": self.model_name if self.model else None,
            "reranker_model": self.reranker_model_name if self.reranker else None,
            "index_size": self.faiss_index.ntotal if self.faiss_index else 0,
        }

    # ------------------------------------------------------------------
    # PDF processing
    # ------------------------------------------------------------------

    def _load_pdfs(self):
        """Load and semantically chunk PDFs."""
        pdf_dir_path = Path(self.pdf_dir)
        pdf_files = list(pdf_dir_path.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDFs found in {pdf_dir_path}")
            return

        for pdf_path in pdf_files:
            logger.info(f"Processing: {pdf_path.name}")
            try:
                self._process_pdf(pdf_path)
            except Exception as e:
                logger.error(f"Error processing {pdf_path.name}: {str(e)}")

    def _process_pdf(self, pdf_path: Path):
        """Extract text from PDF and apply semantic chunking."""
        reader = PdfReader(pdf_path)
        full_text = ""

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            full_text += f"\n[Page {page_num + 1}]\n{text}"

        chunks = self._semantic_chunk(full_text, pdf_path.name)

        for chunk in chunks:
            self.chunks.append(chunk)
            self.chunk_metadata.append({
                "source": pdf_path.name,
                "type": "medical_document"
            })

    def _semantic_chunk(self, text: str, source: str) -> List[str]:
        """
        Semantically chunk text by drug names / headers, falling back to
        character-based chunking when necessary.
        """
        chunks: List[str] = []

        patterns = [
            r"(?i)^#+\s+.+$",
            r"(?i)^[A-Z][A-Z0-9\s\-]+:$",
            r"(?i)^[A-Z][A-Z0-9\s]+$",
            r"(?i)^Drug:\s+(.+)$",
            r"(?i)^Medication:\s+(.+)$",
        ]

        lines = text.split("\n")
        current_chunk: List[str] = []
        current_length = 0

        for line in lines:
            line = line.strip()
            is_boundary = any(re.match(pattern, line) for pattern in patterns)

            if is_boundary and current_length > 0:
                chunk_text = "\n".join(current_chunk).strip()
                if len(chunk_text) > 50:
                    chunks.append(chunk_text)
                current_chunk = []
                current_length = 0

            if line:
                current_chunk.append(line)
                current_length += len(line) + 1

            if current_length > self.chunk_size:
                chunk_text = "\n".join(current_chunk).strip()
                if len(chunk_text) > 50:
                    chunks.append(chunk_text)
                overlap_lines = current_chunk[-int(self.chunk_overlap / 20):]
                current_chunk = overlap_lines
                current_length = sum(len(l) + 1 for l in overlap_lines)

        if current_chunk:
            chunk_text = "\n".join(current_chunk).strip()
            if len(chunk_text) > 50:
                chunks.append(chunk_text)

        if len(chunks) < 3:
            chunks = self._character_chunk(text)

        logger.info(f"  Created {len(chunks)} chunks from {source}")
        return chunks

    def _character_chunk(self, text: str) -> List[str]:
        """Fallback character-based chunking."""
        chunks: List[str] = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            if end < len(text):
                last_period = text.rfind(".", start, end)
                if last_period > start:
                    end = last_period + 1

            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap

        return chunks

    # ------------------------------------------------------------------
    # FAISS helpers
    # ------------------------------------------------------------------

    def _create_faiss_index(self):
        """Create FAISS index from chunks."""
        if not self.chunks:
            logger.warning("No chunks to index")
            return

        logger.info("Embedding chunks…")
        embeddings = self.model.encode(
            self.chunks,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        embedding_dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatL2(embedding_dim)
        self.faiss_index.add(embeddings.astype(np.float32))

        logger.info(
            f"✅ FAISS index created with {self.faiss_index.ntotal} vectors")

    def _save_cached_index(self):
        """Save FAISS index and chunk data to cache."""
        try:
            cache_dir_path = Path(self.cache_dir)
            index_path = cache_dir_path / "faiss_index.bin"
            chunks_path = cache_dir_path / "chunks.pkl"
            metadata_path = cache_dir_path / "metadata.pkl"

            faiss.write_index(self.faiss_index, str(index_path))

            with open(chunks_path, "wb") as f:
                pickle.dump(self.chunks, f)

            with open(metadata_path, "wb") as f:
                pickle.dump(self.chunk_metadata, f)

            logger.info(f"✅ Cache saved to {cache_dir_path}")

        except Exception as e:
            logger.error(f"Failed to save cache: {str(e)}")

    def _load_cached_index(self) -> bool:
        """
        Load FAISS index and chunk data from cache.

        The sentence-transformer model is loaded via _load_model() so that
        a local copy is always preferred over a network download.
        """
        try:
            cache_dir_path = Path(self.cache_dir)
            index_path = cache_dir_path / "faiss_index.bin"
            chunks_path = cache_dir_path / "chunks.pkl"
            metadata_path = cache_dir_path / "metadata.pkl"

            if not all(p.exists() for p in [index_path, chunks_path, metadata_path]):
                return False

            # Load model from local cache (no network call after first run)
            self._load_model()

            self.faiss_index = faiss.read_index(str(index_path))

            with open(chunks_path, "rb") as f:
                self.chunks = pickle.load(f)

            with open(metadata_path, "rb") as f:
                self.chunk_metadata = pickle.load(f)

            self._initialized = True
            return True

        except Exception as e:
            logger.error(f"Failed to load cached index: {str(e)}")
            return False


# ---------------------------------------------------------------------------
# Module-level helpers (used by the backend / test suite)
# ---------------------------------------------------------------------------

_rag_system: Optional[MedicalRAGSystem] = None


def get_rag_system() -> MedicalRAGSystem:
    """Get or create the singleton RAG system instance."""
    global _rag_system
    if _rag_system is None:
        _rag_system = MedicalRAGSystem()
    return _rag_system


def retrieve_context(query: str, top_k: int = DEFAULT_TOP_K) -> str:
    """
    Retrieve formatted medical context for a query.

    Args:
        query: User question
        top_k: Number of chunks to retrieve

    Returns:
        Formatted context string for the LLM
    """
    rag = get_rag_system()

    if not rag._initialized:
        return ""

    chunks = rag.retrieve(query, top_k=top_k)

    if not chunks:
        return ""

    context = "📚 **Medical Context from Knowledge Base:**\n\n"
    for i, chunk in enumerate(chunks, 1):
        context += f"**Source {i}:**\n{chunk}\n\n"

    return context
