# Knowledge-Base Search Engine

A Retrieval-Augmented Generation (RAG) system built with FastAPI that can ingest documents, create embeddings, and answer questions based on the knowledge base.

## Features

- **Document Ingestion**: Process PDF and TXT files with OCR support for scanned documents
- **Text Chunking**: Intelligent text splitting with configurable chunk size and overlap
- **Vector Search**: FAISS-based similarity search for fast retrieval
- **Multiple Embedding Models**: Support for OpenAI embeddings and sentence-transformers
- **LLM Integration**: OpenAI GPT-4 or local Hugging Face models for answer generation
- **RESTful API**: FastAPI-based endpoints for document upload and querying
- **Docker Support**: Easy deployment with Docker and docker-compose

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Document      │    │   Embedding      │    │   Vector        │
│   Processor     │───▶│   Manager        │───▶│   Database      │
│                 │    │                  │    │   (FAISS)       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐             │
│   Query Engine  │    │   Vector         │             │
│   (LLM)         │◀───│   Retriever      │◀────────────┘
│                 │    │                  │
└─────────────────┘    └──────────────────┘
```

## Project Structure

```
knowledge-base-search-engine/
├── src/
│   ├── api/
│   │   └── main.py              # FastAPI application
│   ├── ingest.py                # Document processing module
│   ├── embeddings.py            # Embedding generation
│   ├── retriever.py             # FAISS vector database
│   └── query_engine.py          # LLM integration
├── data/                        # Vector database storage
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose setup
├── env.example                  # Environment variables template
└── README.md                    # This file
```

## Installation

### Option 1: Local Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd knowledge-base-search-engine
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR (for PDF OCR support)**
   
   **Ubuntu/Debian:**
   ```bash
   sudo apt-get install tesseract-ocr
   ```
   
   **macOS:**
   ```bash
   brew install tesseract
   ```
   
   **Windows:**
   Download from [GitHub releases](https://github.com/UB-Mannheim/tesseract/wiki)

5. **Set up environment variables**
   ```bash
   cp env.example .env
   # Edit .env and add your OpenAI API key
   ```

### Option 2: Docker Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd knowledge-base-search-engine
   ```

2. **Set up environment variables**
   ```bash
   cp env.example .env
   # Edit .env and add your OpenAI API key
   ```

3. **Run with Docker Compose**
   ```bash
   docker-compose up --build
   ```

## Configuration

### Environment Variables

Create a `.env` file based on `env.example`:

```env
# Required: OpenAI API Key
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Model configurations
EMBEDDING_MODEL=text-embedding-ada-002
LLM_MODEL=gpt-4
LOCAL_EMBEDDING_MODEL=all-MiniLM-L6-v2
LOCAL_LLM_MODEL=microsoft/DialoGPT-medium

# Optional: Server configuration
HOST=0.0.0.0
PORT=8000
DEBUG=True
```

### Model Options

**Embedding Models:**
- OpenAI: `text-embedding-ada-002` (requires API key)
- Local: `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, `paraphrase-multilingual-MiniLM-L12-v2`

**LLM Models:**
- OpenAI: `gpt-4`, `gpt-3.5-turbo` (requires API key)
- Local: `microsoft/DialoGPT-medium`, `facebook/blenderbot-400M-distill`

## Usage

### Starting the Server

**Local:**
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Docker:**
```bash
docker-compose up
```

The API will be available at `http://localhost:8000`

### API Endpoints

#### 1. Health Check
```bash
GET /
```

#### 2. Ingest Documents
```bash
POST /ingest
```

**Parameters:**
- `files`: List of PDF/TXT files (multipart/form-data)
- `chunk_size`: Size of text chunks (default: 500 tokens)
- `chunk_overlap`: Overlap between chunks (default: 50 tokens)

**Example:**
```bash
curl -X POST "http://localhost:8000/ingest" \
     -F "files=@document1.pdf" \
     -F "files=@document2.txt" \
     -F "chunk_size=500" \
     -F "chunk_overlap=50"
```

#### 3. Query Knowledge Base
```bash
POST /query
```

**Parameters:**
- `question`: Your question (form data)
- `top_k`: Number of relevant chunks to retrieve (default: 5)

**Example:**
```bash
curl -X POST "http://localhost:8000/query" \
     -F "question=What is machine learning?" \
     -F "top_k=5"
```

**Response:**
```json
{
  "question": "What is machine learning?",
  "answer": "Machine learning is a subset of artificial intelligence...",
  "sources": [
    {
      "source_file": "ml_handbook.pdf",
      "chunk_index": 3,
      "similarity_score": 0.85,
      "preview": "Machine learning algorithms learn from data..."
    }
  ]
}
```

#### 4. Get Statistics
```bash
GET /stats
```

Returns information about the knowledge base including document count, chunk count, and model information.

### Python Client Example

```python
import requests

# Ingest documents
with open('document.pdf', 'rb') as f:
    files = {'files': f}
    response = requests.post('http://localhost:8000/ingest', files=files)
    print(response.json())

# Query the knowledge base
query_data = {'question': 'What is artificial intelligence?'}
response = requests.post('http://localhost:8000/query', data=query_data)
result = response.json()
print(f"Answer: {result['answer']}")
print(f"Sources: {result['sources']}")
```

## Document Processing

### Supported Formats
- **PDF**: Text extraction with OCR fallback for scanned documents
- **TXT**: Plain text files with UTF-8 or Latin-1 encoding

### Text Processing Pipeline
1. **Extraction**: Use PyMuPDF for PDFs, fallback to pdfplumber if needed
2. **OCR**: Use Tesseract for scanned PDF pages
3. **Cleaning**: Remove excessive whitespace, special characters
4. **Chunking**: Split text into overlapping chunks of configurable size
5. **Embedding**: Generate vector representations using OpenAI or sentence-transformers
6. **Storage**: Store embeddings in FAISS vector database

### Chunking Strategy
- Default chunk size: 500 tokens
- Default overlap: 50 tokens
- Preserves sentence boundaries
- Maintains context across chunks

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/
flake8 src/
```

### Adding New Features

1. **New Document Types**: Extend `DocumentProcessor` class
2. **Custom Embeddings**: Implement new embedding models in `EmbeddingManager`
3. **Alternative Vector DBs**: Replace FAISS in `VectorRetriever`
4. **Different LLMs**: Add new models to `QueryEngine`

## Troubleshooting

### Common Issues

1. **OpenAI API Errors**
   - Verify API key is set correctly
   - Check API quota and billing
   - Ensure internet connection

2. **OCR Issues**
   - Install Tesseract OCR system package
   - For Docker, OCR is included in the image

3. **Memory Issues**
   - Reduce chunk size for large documents
   - Use smaller embedding models
   - Process documents in batches

4. **Performance Issues**
   - Use GPU-enabled FAISS (`faiss-gpu`)
   - Enable model caching
   - Optimize chunk overlap settings

### Logs
The application logs important events. Check console output for:
- Document processing status
- Embedding generation progress
- Search query results
- Error messages

## License

This project is licensed under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the API documentation at `http://localhost:8000/docs`
3. Open an issue on GitHub

## Acknowledgments

- FastAPI for the web framework
- FAISS for vector similarity search
- OpenAI for embedding and language models
- Hugging Face for transformer models
- PyMuPDF and pdfplumber for PDF processing
