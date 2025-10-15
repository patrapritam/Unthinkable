"""
Document ingestion module for processing PDF and TXT files
"""
import PyPDF2
import pdfplumber
import io
import re
from typing import List, Dict, Any
import logging

# Optional OCR support
try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles document processing for PDF and TXT files"""
    
    def __init__(self):
        self.supported_formats = ['.pdf', '.txt']
    
    def process_document(self, content: bytes, filename: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
        """
        Process a document and return text chunks
        
        Args:
            content: File content as bytes
            filename: Name of the file
            chunk_size: Target size for text chunks in tokens
            chunk_overlap: Overlap between chunks in tokens
        
        Returns:
            List of text chunks
        """
        try:
            # Extract text based on file type
            if filename.lower().endswith('.pdf'):
                text = self._extract_pdf_text(content)
            elif filename.lower().endswith('.txt'):
                text = self._extract_txt_text(content)
            else:
                raise ValueError(f"Unsupported file format: {filename}")
            
            if not text or not text.strip():
                logger.warning(f"No text extracted from {filename}")
                return []
            
            # Clean and preprocess text
            text = self._clean_text(text)
            
            # Chunk the text
            chunks = self._chunk_text(text, chunk_size, chunk_overlap)
            
            logger.info(f"Processed {filename}: {len(chunks)} chunks created")
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing {filename}: {str(e)}")
            raise
    
    def _extract_pdf_text(self, content: bytes) -> str:
        """Extract text from PDF using PyPDF2 and pdfplumber with optional OCR fallback"""
        try:
            # Try PyPDF2 first
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            text = ""
            
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                page_text = page.extract_text()
                
                # Check if page has extractable text
                if page_text and page_text.strip():
                    text += page_text + "\n"
                else:
                    # For scanned pages, we'll rely on pdfplumber's OCR capabilities
                    logger.info(f"Page {page_num + 1} appears to be scanned")
                    # Note: We do not extract images for OCR here; we fall back below.
            
            if text.strip():
                return text
            
            # If PyPDF2 didn't extract much text, try pdfplumber
            logger.info("PyPDF2 extracted minimal text, trying pdfplumber")
            
        except Exception as e:
            logger.warning(f"PyPDF2 failed, trying pdfplumber: {str(e)}")
        
        try:
            # Fallback to pdfplumber (better for complex PDFs and OCR)
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            if text.strip():
                return text
            
            # As a last resort, if OCR is available, try simple page image OCR
            if not OCR_AVAILABLE:
                logger.info("OCR not available. Install pytesseract and Pillow for OCR support.")
                return ""
            
            ocr_text = ""
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                for page in pdf.pages:
                    try:
                        img = page.to_image(resolution=200).original
                        ocr_text += pytesseract.image_to_string(img) + "\n"
                    except Exception:
                        continue
            return ocr_text
            
        except Exception as e2:
            logger.error(f"Both PyPDF2 and pdfplumber failed: {str(e2)}")
            raise Exception(f"Failed to extract text from PDF: {str(e2)}")
    
    def _extract_txt_text(self, content: bytes) -> str:
        """Extract text from TXT file"""
        try:
            # Try UTF-8 first
            return content.decode('utf-8')
        except UnicodeDecodeError:
            try:
                # Fallback to latin-1
                return content.decode('latin-1')
            except UnicodeDecodeError:
                raise Exception("Unable to decode text file. Please ensure the file is encoded in UTF-8 or Latin-1")
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\'\/]', '', text)
        
        # Remove page numbers and headers/footers (simple heuristics)
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            # Skip lines that are likely page numbers or headers
            if (len(line) < 3 or 
                re.match(r'^\d+$', line) or  # Just numbers
                re.match(r'^page \d+$', line.lower()) or  # Page X
                len(line.split()) < 2):  # Very short lines
                continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _chunk_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Input text to chunk
            chunk_size: Target size in tokens (approximate)
            chunk_overlap: Overlap between chunks in tokens
        
        Returns:
            List of text chunks
        """
        # Simple token approximation (splitting on whitespace)
        words = text.split()
        
        if len(words) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(words):
            # Calculate end position
            end = min(start + chunk_size, len(words))
            
            # Create chunk
            chunk_words = words[start:end]
            chunk = ' '.join(chunk_words)
            
            # Only add if chunk is not empty
            if chunk.strip():
                chunks.append(chunk.strip())
            
            # Move start position with overlap
            start = end - chunk_overlap
            
            # Avoid infinite loop
            if start >= len(words) - chunk_overlap:
                break
        
        return chunks
    
    def get_document_info(self, content: bytes, filename: str) -> Dict[str, Any]:
        """Get basic information about a document"""
        try:
            if filename.lower().endswith('.pdf'):
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
                info = {
                    "filename": filename,
                    "type": "PDF",
                    "pages": len(pdf_reader.pages),
                    "size_bytes": len(content)
                }
                return info
            elif filename.lower().endswith('.txt'):
                text = self._extract_txt_text(content)
                return {
                    "filename": filename,
                    "type": "TXT",
                    "characters": len(text),
                    "words": len(text.split()),
                    "size_bytes": len(content)
                }
            else:
                return {"filename": filename, "type": "UNKNOWN", "size_bytes": len(content)}
        except Exception as e:
            return {"filename": filename, "error": str(e)}
