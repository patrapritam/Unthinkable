"""
FastAPI main application for Knowledge-Base Search Engine
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn
import os
from typing import List, Dict, Any
import json

try:
    from ..ingest import DocumentProcessor
    from ..embeddings import EmbeddingManager
    from ..retriever import VectorRetriever
    from ..query_engine import QueryEngine
except ImportError:
    # For direct execution
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ingest import DocumentProcessor
    from embeddings import EmbeddingManager
    from retriever import VectorRetriever
    from query_engine import QueryEngine

app = FastAPI(
    title="Knowledge-Base Search Engine",
    description="RAG-based document search and question answering system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
import os
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Initialize components
doc_processor = DocumentProcessor()
embedding_manager = EmbeddingManager()
vector_retriever = VectorRetriever(embedding_manager)
query_engine = QueryEngine(vector_retriever, embedding_manager)

@app.on_event("startup")
async def startup_event():
    """Initialize the vector database on startup"""
    try:
        vector_retriever.load_index()
        print("Vector database loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load existing vector database: {e}")
        print("A new database will be created on first document ingestion")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend interface"""
    import os
    static_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static", "index.html")
    try:
        with open(static_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return {"message": "Knowledge-Base Search Engine is running! Frontend not found."}

@app.get("/api")
async def api_root():
    """API health check endpoint"""
    return {"message": "Knowledge-Base Search Engine API is running!"}

@app.post("/ingest")
async def ingest_documents(
    files: List[UploadFile] = File(...),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(50)
):
    """
    Ingest multiple documents for knowledge base
    
    Args:
        files: List of uploaded files (PDF/TXT)
        chunk_size: Size of text chunks (default: 500 tokens)
        chunk_overlap: Overlap between chunks (default: 50 tokens)
    
    Returns:
        JSON response with ingestion status
    """
    try:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided")
        
        results = []
        
        for file in files:
            if not file.filename:
                continue
                
            # Validate file type
            if not file.filename.lower().endswith(('.pdf', '.txt')):
                results.append({
                    "filename": file.filename,
                    "status": "skipped",
                    "reason": "Unsupported file type. Only PDF and TXT files are supported."
                })
                continue
            
            try:
                # Read file content
                content = await file.read()
                
                # Process document
                chunks = doc_processor.process_document(
                    content=content,
                    filename=file.filename,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
                
                if not chunks:
                    results.append({
                        "filename": file.filename,
                        "status": "failed",
                        "reason": "No text could be extracted from the document"
                    })
                    continue
                
                # Generate embeddings and store in vector database
                vector_retriever.add_documents(chunks, file.filename)
                
                results.append({
                    "filename": file.filename,
                    "status": "success",
                    "chunks_created": len(chunks),
                    "total_tokens": sum(len(chunk.split()) for chunk in chunks)
                })
                
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "status": "failed",
                    "reason": str(e)
                })
        
        # Save the updated vector database
        vector_retriever.save_index()
        
        return JSONResponse(content={
            "message": "Document ingestion completed",
            "results": results
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/query")
async def query_knowledge_base(
    question: str = Form(...),
    top_k: int = Form(5)
):
    """
    Query the knowledge base with a question
    
    Args:
        question: User's question
        top_k: Number of top relevant chunks to retrieve (default: 5)
    
    Returns:
        JSON response with answer and sources
    """
    try:
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        # Get answer from query engine
        result = query_engine.query(question, top_k=top_k)
        
        return JSONResponse(content={
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"]
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.get("/stats")
async def get_stats():
    """Get statistics about the knowledge base"""
    try:
        stats = vector_retriever.get_stats()
        return JSONResponse(content=stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
