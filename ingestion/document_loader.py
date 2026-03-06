import os
from pypdf import PdfReader
import requests
from bs4 import BeautifulSoup
from typing import List, Optional

class DocumentLoader:
    """Loads documents from various sources: PDFs, text files, and Web URLs."""

    @staticmethod
    def load_text_file(filepath: str) -> str:
        """Loads a plain text file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()

    @staticmethod
    def load_pdf(filepath: str) -> str:
        """Extracts text from a PDF file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        text = []
        reader = PdfReader(filepath)
        for page in reader.pages:
            extracted_text = page.extract_text()
            if extracted_text:
                text.append(extracted_text)
                
        return "\n".join(text)

    @staticmethod
    def load_webpage(url: str) -> str:
        """Extracts main text content from a web page."""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
                
            text = soup.get_text(separator=' ', strip=True)
            return text
        except Exception as e:
            return f"Error loading webpage: {str(e)}"

    @staticmethod
    def load_document(source: str) -> str:
        """Main loader method that routes to specific loaders based on file type/URL."""
        if source.startswith("http://") or source.startswith("https://"):
            return DocumentLoader.load_webpage(source)
        elif source.lower().endswith(".pdf"):
            return DocumentLoader.load_pdf(source)
        elif source.lower().endswith(".txt"):
            return DocumentLoader.load_text_file(source)
        else:
            raise ValueError("Unsupported source format. Must be PDF, TXT, or URL.")
