from typing import List, Dict
from llm.gemini_interface import GeminiInterface

class RelationshipExtractor:
    """Extracts relationships between entities from text."""

    def __init__(self, llm: GeminiInterface):
        self.llm = llm
        
    def extract(self, text: str, entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Extracts relationships between the provided entities in the given text.
        Returns a list of dicts with 'source', 'target', and 'relation'.
        """
        entity_names = [e["name"] for e in entities]
        
        prompt = f"""
        You are an expert relationship extractor. Given the text and a list of entities, 
        extract the relationships between these entities based ONLY on the text.
        
        Entities list: {entity_names}
        
        Return the result EXACTLY as a JSON list of objects like this:
        [
          {{"source": "GraphRAG", "target": "Knowledge Graph", "relation": "uses"}},
          {{"source": "Knowledge Graph", "target": "Reasoning", "relation": "supports"}}
        ]
        
        Text to process:
        "{text}"
        """
        
        response = self.llm.generate_json(prompt)
        
        if isinstance(response, list):
            return response
        elif isinstance(response, dict) and 'relationships' in response:
            return response['relationships']
        return []
