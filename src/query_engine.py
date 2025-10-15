"""
Query engine module for processing user queries and generating answers using LLM
"""
import os
import logging
from typing import List, Dict, Any, Optional
import json

try:
    from .retriever import VectorRetriever, DocumentChunk
    from .embeddings import EmbeddingManager
except ImportError:
    from retriever import VectorRetriever, DocumentChunk
    from embeddings import EmbeddingManager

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
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    import torch
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    HUGGINGFACE_AVAILABLE = False
    logger.warning("Transformers library not available. Install with: pip install transformers torch")

class QueryEngine:
    """Handles query processing and answer generation using LLM"""
    
    def __init__(self, vector_retriever: VectorRetriever, embedding_manager: EmbeddingManager):
        """
        Initialize query engine
        
        Args:
            vector_retriever: VectorRetriever instance
            embedding_manager: EmbeddingManager instance
        """
        self.vector_retriever = vector_retriever
        self.embedding_manager = embedding_manager
        self.openai_client = None
        self.local_model = None
        self.use_openai = True
        
        # Initialize LLM
        self._initialize_llm()
        
        # Default prompt template
        self.prompt_template = """Using the following documents, answer the user's question succinctly and cite sources.

Documents:
{documents}

Question: {question}

Answer:"""
    
    def _initialize_llm(self):
        """Initialize the LLM for answer generation"""
        # Try OpenAI first
        if OPENAI_AVAILABLE:
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                try:
                    self.openai_client = openai.OpenAI(api_key=api_key)
                    # Test the connection
                    self._test_openai_connection()
                    logger.info("OpenAI LLM initialized successfully")
                    return
                except Exception as e:
                    logger.warning(f"Failed to initialize OpenAI: {str(e)}")
        
        # Fallback to local model
        if HUGGINGFACE_AVAILABLE:
            try:
                self._initialize_local_model()
                self.use_openai = False
                logger.info("Local LLM initialized successfully")
                return
            except Exception as e:
                logger.error(f"Failed to initialize local model: {str(e)}")
        
        logger.warning("No LLM available. Install OpenAI or transformers library.")
    
    def _test_openai_connection(self):
        """Test OpenAI API connection"""
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            logger.info("OpenAI API connection test successful")
        except Exception as e:
            raise Exception(f"OpenAI API connection failed: {str(e)}")
    
    def _initialize_local_model(self):
        """Initialize local Hugging Face model"""
        try:
            # Use a smaller, efficient model for local inference
            model_name = "microsoft/DialoGPT-medium"  # Good for Q&A
            
            self.local_model = pipeline(
                "text-generation",
                model=model_name,
                tokenizer=model_name,
                device=0 if torch.cuda.is_available() else -1,
                max_length=512,
                do_sample=True,
                temperature=0.7
            )
            logger.info(f"Local model {model_name} loaded successfully")
        except Exception as e:
            raise Exception(f"Failed to load local model: {str(e)}")
    
    def query(self, question: str, top_k: int = 5, max_context_length: int = 4000) -> Dict[str, Any]:
        """
        Process a user query and return an answer with sources
        
        Args:
            question: User's question
            top_k: Number of relevant chunks to retrieve
            max_context_length: Maximum length of context to use
        
        Returns:
            Dictionary with answer and sources
        """
        try:
            # Retrieve relevant chunks
            logger.info(f"Searching for relevant chunks for query: {question[:100]}...")
            results = self.vector_retriever.search(question, top_k=top_k)
            
            if not results:
                return {
                    "answer": "I couldn't find any relevant information in the knowledge base to answer your question.",
                    "sources": []
                }
            
            # Prepare context from retrieved chunks
            context_chunks = []
            sources = []
            context_length = 0
            
            for chunk, score in results:
                if context_length + len(chunk.text) > max_context_length:
                    break
                
                context_chunks.append(chunk.text)
                sources.append({
                    "source_file": chunk.source_file,
                    "chunk_index": chunk.chunk_index,
                    "similarity_score": score,
                    "preview": chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
                })
                context_length += len(chunk.text)
            
            # Generate answer using LLM
            if self.use_openai and self.openai_client:
                answer = self._generate_openai_answer(question, context_chunks)
            elif self.local_model:
                answer = self._generate_local_answer(question, context_chunks)
            else:
                # Fallback: return top chunk as answer
                answer = f"Based on the most relevant document:\n\n{context_chunks[0]}"
            
            return {
                "answer": answer,
                "sources": sources
            }
            
        except Exception as e:
            logger.error(f"Query processing failed: {str(e)}")
            return {
                "answer": f"Sorry, I encountered an error while processing your question: {str(e)}",
                "sources": []
            }
    
    def _generate_openai_answer(self, question: str, context_chunks: List[str]) -> str:
        """Generate answer using OpenAI API"""
        try:
            # Prepare context
            documents_text = "\n\n".join([f"Document {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
            
            # Create prompt
            prompt = self.prompt_template.format(
                documents=documents_text,
                question=question
            )
            
            # Generate response
            response = self.openai_client.chat.completions.create(
                model="gpt-4",  # Use GPT-4 for better quality
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided documents. Always cite your sources when possible."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"OpenAI answer generation failed: {str(e)}")
            raise
    
    def _generate_local_answer(self, question: str, context_chunks: List[str]) -> str:
        """Generate answer using local model"""
        try:
            # Prepare context
            documents_text = "\n\n".join(context_chunks)
            
            # Create prompt
            prompt = f"Context: {documents_text}\n\nQuestion: {question}\nAnswer:"
            
            # Generate response
            response = self.local_model(
                prompt,
                max_length=len(prompt.split()) + 150,  # Add some tokens for response
                num_return_sequences=1,
                pad_token_id=self.local_model.tokenizer.eos_token_id
            )
            
            # Extract answer from response
            generated_text = response[0]['generated_text']
            answer = generated_text[len(prompt):].strip()
            
            # Clean up the answer
            if answer.startswith("Answer:"):
                answer = answer[7:].strip()
            
            return answer if answer else "I couldn't generate a proper answer from the available context."
            
        except Exception as e:
            logger.error(f"Local model answer generation failed: {str(e)}")
            raise
    
    def set_prompt_template(self, template: str):
        """
        Set custom prompt template
        
        Args:
            template: Prompt template with {documents} and {question} placeholders
        """
        if "{documents}" not in template or "{question}" not in template:
            raise ValueError("Template must contain {documents} and {question} placeholders")
        
        self.prompt_template = template
        logger.info("Prompt template updated")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current LLM"""
        info = {
            "openai_available": OPENAI_AVAILABLE,
            "huggingface_available": HUGGINGFACE_AVAILABLE,
            "using_openai": self.use_openai and self.openai_client is not None,
            "using_local": not self.use_openai and self.local_model is not None
        }
        
        if self.use_openai and self.openai_client:
            info["model"] = "OpenAI GPT-4"
        elif self.local_model:
            info["model"] = "Local Hugging Face Model"
        else:
            info["model"] = "None"
        
        return info
    
    def batch_query(self, questions: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch
        
        Args:
            questions: List of questions to process
            top_k: Number of relevant chunks to retrieve for each question
        
        Returns:
            List of results for each question
        """
        results = []
        for question in questions:
            result = self.query(question, top_k=top_k)
            results.append(result)
        return results
