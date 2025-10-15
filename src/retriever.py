"""
Vector retriever module using FAISS for similarity search
"""
import os
import pickle
import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import faiss
from dataclasses import dataclass

try:
    from .embeddings import EmbeddingManager
except ImportError:
    from embeddings import EmbeddingManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Represents a chunk of document with metadata"""
    text: str
    source_file: str
    chunk_index: int
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class VectorRetriever:
    """Handles vector storage and retrieval using FAISS"""
    
    def __init__(self, embedding_manager: EmbeddingManager, index_path: str = "data/faiss_index"):
        """
        Initialize vector retriever
        
        Args:
            embedding_manager: EmbeddingManager instance
            index_path: Path to store FAISS index and metadata
        """
        self.embedding_manager = embedding_manager
        self.index_path = index_path
        self.chunks_metadata_path = os.path.join(index_path, "chunks_metadata.pkl")
        
        # Create directory if it doesn't exist
        os.makedirs(index_path, exist_ok=True)
        
        # Initialize FAISS index
        self.index = None
        self.chunks_metadata = []
        self.is_initialized = False
        
        # Initialize index
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize or load FAISS index"""
        embedding_dim = self.embedding_manager.get_embedding_dimension()
        
        # Try to load existing index
        if self.load_index():
            logger.info(f"Loaded existing FAISS index with {self.index.ntotal} vectors")
            self.is_initialized = True
            return
        
        # Create new index
        try:
            # Use IndexFlatIP for cosine similarity (inner product on normalized vectors)
            self.index = faiss.IndexFlatIP(embedding_dim)
            logger.info(f"Created new FAISS index with dimension {embedding_dim}")
            self.is_initialized = True
        except Exception as e:
            logger.error(f"Failed to initialize FAISS index: {str(e)}")
            raise
    
    def add_documents(self, chunks: List[str], source_file: str):
        """
        Add document chunks to the vector database
        
        Args:
            chunks: List of text chunks
            source_file: Source file name
        """
        if not chunks:
            return
        
        try:
            # Generate embeddings for all chunks
            logger.info(f"Generating embeddings for {len(chunks)} chunks from {source_file}")
            embeddings = self.embedding_manager.get_embeddings(chunks)
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add to FAISS index
            self.index.add(embeddings.astype('float32'))
            
            # Store metadata for each chunk
            for i, chunk in enumerate(chunks):
                chunk_metadata = DocumentChunk(
                    text=chunk,
                    source_file=source_file,
                    chunk_index=i,
                    metadata={
                        "total_chunks": len(chunks),
                        "chunk_size": len(chunk.split()),
                        "char_count": len(chunk)
                    }
                )
                self.chunks_metadata.append(chunk_metadata)
            
            logger.info(f"Added {len(chunks)} chunks from {source_file} to vector database")
            
        except Exception as e:
            logger.error(f"Failed to add documents from {source_file}: {str(e)}")
            raise
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """
        Search for most similar chunks to the query
        
        Args:
            query: Search query text
            top_k: Number of top results to return
            
        Returns:
            List of tuples (DocumentChunk, similarity_score)
        """
        if not self.is_initialized or self.index.ntotal == 0:
            logger.warning("Vector database is empty")
            return []
        
        try:
            # Generate embedding for query
            query_embedding = self.embedding_manager.get_embedding(query)
            query_embedding = query_embedding.reshape(1, -1).astype('float32')
            
            # Normalize for cosine similarity
            faiss.normalize_L2(query_embedding)
            
            # Search
            scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
            
            # Get results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for empty results
                    break
                
                chunk = self.chunks_metadata[idx]
                results.append((chunk, float(score)))
            
            logger.info(f"Retrieved {len(results)} results for query")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise
    
    def save_index(self):
        """Save FAISS index and metadata to disk"""
        try:
            if not self.is_initialized:
                logger.warning("No index to save")
                return
            
            # Save FAISS index
            index_file = os.path.join(self.index_path, "faiss_index.bin")
            faiss.write_index(self.index, index_file)
            
            # Save metadata
            with open(self.chunks_metadata_path, 'wb') as f:
                pickle.dump(self.chunks_metadata, f)
            
            logger.info(f"Saved FAISS index and metadata to {self.index_path}")
            
        except Exception as e:
            logger.error(f"Failed to save index: {str(e)}")
            raise
    
    def load_index(self) -> bool:
        """
        Load FAISS index and metadata from disk
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            index_file = os.path.join(self.index_path, "faiss_index.bin")
            
            if not os.path.exists(index_file) or not os.path.exists(self.chunks_metadata_path):
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(index_file)
            
            # Load metadata
            with open(self.chunks_metadata_path, 'rb') as f:
                self.chunks_metadata = pickle.load(f)
            
            logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to load existing index: {str(e)}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector database"""
        if not self.is_initialized:
            return {"status": "not_initialized"}
        
        # Count documents by source
        source_counts = {}
        total_chunks = len(self.chunks_metadata)
        total_words = 0
        
        for chunk in self.chunks_metadata:
            source = chunk.source_file
            source_counts[source] = source_counts.get(source, 0) + 1
            total_words += chunk.metadata.get("chunk_size", 0)
        
        return {
            "total_chunks": total_chunks,
            "total_vectors": self.index.ntotal if self.index else 0,
            "embedding_dimension": self.embedding_manager.get_embedding_dimension(),
            "total_words": total_words,
            "documents": source_counts,
            "model_info": self.embedding_manager.get_model_info()
        }
    
    def clear_index(self):
        """Clear all data from the vector database"""
        try:
            embedding_dim = self.embedding_manager.get_embedding_dimension()
            self.index = faiss.IndexFlatIP(embedding_dim)
            self.chunks_metadata = []
            
            # Remove saved files
            index_file = os.path.join(self.index_path, "faiss_index.bin")
            if os.path.exists(index_file):
                os.remove(index_file)
            
            if os.path.exists(self.chunks_metadata_path):
                os.remove(self.chunks_metadata_path)
            
            logger.info("Cleared vector database")
            
        except Exception as e:
            logger.error(f"Failed to clear index: {str(e)}")
            raise
    
    def get_chunks_by_source(self, source_file: str) -> List[DocumentChunk]:
        """Get all chunks from a specific source file"""
        return [chunk for chunk in self.chunks_metadata if chunk.source_file == source_file]
    
    def remove_source(self, source_file: str):
        """Remove all chunks from a specific source file"""
        try:
            # Find indices to remove
            indices_to_remove = []
            for i, chunk in enumerate(self.chunks_metadata):
                if chunk.source_file == source_file:
                    indices_to_remove.append(i)
            
            if not indices_to_remove:
                logger.warning(f"No chunks found for source file: {source_file}")
                return
            
            # Remove from metadata
            for i in reversed(indices_to_remove):
                self.chunks_metadata.pop(i)
            
            # Rebuild index
            self._rebuild_index()
            
            logger.info(f"Removed {len(indices_to_remove)} chunks from {source_file}")
            
        except Exception as e:
            logger.error(f"Failed to remove source {source_file}: {str(e)}")
            raise
    
    def _rebuild_index(self):
        """Rebuild FAISS index from current metadata"""
        if not self.chunks_metadata:
            embedding_dim = self.embedding_manager.get_embedding_dimension()
            self.index = faiss.IndexFlatIP(embedding_dim)
            return
        
        try:
            # Extract texts
            texts = [chunk.text for chunk in self.chunks_metadata]
            
            # Generate embeddings
            embeddings = self.embedding_manager.get_embeddings(texts)
            faiss.normalize_L2(embeddings)
            
            # Create new index
            embedding_dim = self.embedding_manager.get_embedding_dimension()
            self.index = faiss.IndexFlatIP(embedding_dim)
            self.index.add(embeddings.astype('float32'))
            
            logger.info(f"Rebuilt index with {len(self.chunks_metadata)} vectors")
            
        except Exception as e:
            logger.error(f"Failed to rebuild index: {str(e)}")
            raise
