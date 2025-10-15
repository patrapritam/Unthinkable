"""
Embeddings module for generating vector representations of text
"""
import os
import logging
from typing import List, Union, Optional
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI library not available. Install with: pip install openai")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers library not available. Install with: pip install sentence-transformers")

class EmbeddingManager:
    """Manages text embeddings using OpenAI or sentence-transformers"""
    
    def __init__(self, model_name: Optional[str] = None, use_openai: bool = True):
        """
        Initialize embedding manager
        
        Args:
            model_name: Name of the embedding model to use
            use_openai: Whether to use OpenAI embeddings (requires API key)
        """
        self.use_openai = use_openai
        self.model_name = model_name
        self.openai_client = None
        self.sentence_model = None
        self.embedding_dim = None
        
        # Initialize the embedding model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the embedding model based on configuration"""
        if self.use_openai and OPENAI_AVAILABLE:
            self._initialize_openai()
        elif SENTENCE_TRANSFORMERS_AVAILABLE:
            self._initialize_sentence_transformers()
        else:
            raise RuntimeError(
                "No embedding model available. Please install either:\n"
                "1. OpenAI: pip install openai (and set OPENAI_API_KEY)\n"
                "2. sentence-transformers: pip install sentence-transformers"
            )
    
    def _initialize_openai(self):
        """Initialize OpenAI embeddings"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("your_") or "***" in api_key:
            logger.warning("OPENAI_API_KEY not found or invalid. Falling back to sentence-transformers")
            self.use_openai = False
            self._initialize_sentence_transformers()
            return
        
        try:
            self.openai_client = openai.OpenAI(api_key=api_key)
            self.model_name = self.model_name or "text-embedding-ada-002"
            self.embedding_dim = 1536  # OpenAI ada-002 dimension
            
            # Test the connection
            test_embedding = self._get_openai_embedding("test")
            logger.info(f"OpenAI embeddings initialized successfully with model: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI embeddings: {str(e)}")
            logger.info("Falling back to sentence-transformers")
            self.use_openai = False
            self._initialize_sentence_transformers()
    
    def _initialize_sentence_transformers(self):
        """Initialize sentence-transformers model"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise RuntimeError("sentence-transformers library not available")
        
        # Use a good default model if none specified or if it's an OpenAI model name
        if not self.model_name or self.model_name.startswith("text-embedding-"):
            # Use environment variable or default to a good sentence-transformers model
            self.model_name = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        
        try:
            self.sentence_model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.sentence_model.get_sentence_embedding_dimension()
            logger.info(f"Sentence-transformers initialized with model: {self.model_name}")
            logger.info(f"Embedding dimension: {self.embedding_dim}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize sentence-transformers model '{self.model_name}': {str(e)}")
    
    def get_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for a single text
        
        Args:
            text: Input text to embed
            
        Returns:
            Numpy array containing the embedding vector
        """
        if self.use_openai:
            return self._get_openai_embedding(text)
        else:
            return self._get_sentence_transformers_embedding(text)
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for multiple texts
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            Numpy array of shape (len(texts), embedding_dim)
        """
        if self.use_openai:
            return self._get_openai_embeddings(texts)
        else:
            return self._get_sentence_transformers_embeddings(texts)
    
    def _get_openai_embedding(self, text: str) -> np.ndarray:
        """Get embedding using OpenAI API"""
        try:
            response = self.openai_client.embeddings.create(
                input=text,
                model=self.model_name
            )
            return np.array(response.data[0].embedding)
        except Exception as e:
            logger.error(f"OpenAI embedding failed: {str(e)}")
            raise
    
    def _get_openai_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for multiple texts using OpenAI API"""
        try:
            # OpenAI API can handle multiple texts in one call
            response = self.openai_client.embeddings.create(
                input=texts,
                model=self.model_name
            )
            embeddings = [data.embedding for data in response.data]
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"OpenAI batch embedding failed: {str(e)}")
            # Fallback to individual calls
            embeddings = []
            for text in texts:
                embeddings.append(self._get_openai_embedding(text))
            return np.array(embeddings)
    
    def _get_sentence_transformers_embedding(self, text: str) -> np.ndarray:
        """Get embedding using sentence-transformers"""
        try:
            embedding = self.sentence_model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Sentence-transformers embedding failed: {str(e)}")
            raise
    
    def _get_sentence_transformers_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for multiple texts using sentence-transformers"""
        try:
            embeddings = self.sentence_model.encode(texts, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            logger.error(f"Sentence-transformers batch embedding failed: {str(e)}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        return self.embedding_dim
    
    def get_model_info(self) -> dict:
        """Get information about the current embedding model"""
        return {
            "provider": "OpenAI" if self.use_openai else "sentence-transformers",
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "openai_available": OPENAI_AVAILABLE,
            "sentence_transformers_available": SENTENCE_TRANSFORMERS_AVAILABLE
        }
    
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        # Ensure embeddings are normalized for cosine similarity
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return np.dot(embedding1, embedding2) / (norm1 * norm2)
