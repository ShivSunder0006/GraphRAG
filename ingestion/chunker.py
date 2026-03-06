import re
from typing import List

class TextChunker:
    """Chunks text into manageable pieces for LLM processing."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        """Splits text into chunks by overlapping words to maintain context."""
        # Simple whitespace tokenization 
        words = text.split()
        chunks = []
        
        if not words:
            return chunks

        i = 0
        while i < len(words):
            chunk_words = words[i:i + self.chunk_size]
            chunk = " ".join(chunk_words)
            chunks.append(chunk)
            
            # Move forward by chunk_size minus overlap
            i += (self.chunk_size - self.overlap)

            # Ensure we always move forward, prevent infinite loop if overlap >= chunk_size
            if self.chunk_size - self.overlap <= 0:
                i += self.chunk_size
                
        return chunks

    def chunk_by_paragraphs(self, text: str) -> List[str]:
        """Alternative chunking by paragraphs, keeping chunks under max size when possible."""
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = []
        current_length = 0

        for p in paragraphs:
            words = p.split()
            if current_length + len(words) > self.chunk_size and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = [p]
                current_length = len(words)
            else:
                current_chunk.append(p)
                current_length += len(words)
                
        if current_chunk:
            chunks.append("\n\n".join(current_chunk))
            
        return chunks
