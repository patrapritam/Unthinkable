#!/usr/bin/env python3
"""
Simple script to run the Knowledge-Base Search Engine
"""
import uvicorn
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    debug = os.getenv("DEBUG", "True").lower() == "true"
    
    print(f"Starting Knowledge-Base Search Engine on {host}:{port}")
    print(f"Debug mode: {debug}")
    print(f"API documentation available at: http://{host}:{port}/docs")
    
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )
