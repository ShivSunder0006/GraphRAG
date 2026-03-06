import json
from typing import List, Dict
from llm.gemini_interface import GeminiInterface

class EntityExtractor:
    """Extracts key entities from text."""

    def __init__(self, llm: GeminiInterface):
        self.llm = llm
        
    def extract(self, text: str) -> List[Dict[str, str]]:
        """
        Extracts entities from the given text.
        Returns a list of dicts with 'name' and 'type'.
        """
        prompt = f"""
        You are an expert data extractor. Extract the most important entities from the following text.
        Entities should be People, Organizations, Concepts, Places, or Technologies.
        
        Keep the entity names concise.
        
        Return the result EXACTLY as a JSON list of objects like this:
        [
          {{"name": "GraphRAG", "type": "Technology"}},
          {{"name": "Knowledge Graph", "type": "Concept"}}
        ]
        
        Text to process:
        "{text}"
        """
        
        response = self.llm.generate_json(prompt)
        
        if isinstance(response, list):
            return response
        elif isinstance(response, dict) and 'entities' in response:
            return response['entities']
        return []
