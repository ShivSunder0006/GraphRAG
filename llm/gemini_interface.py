import os
import google.generativeai as genai
from typing import Dict, Any, List
import json

class GeminiInterface:
    """Wrapper for Google Gemini API for generation and extraction."""

    def __init__(self, api_key: str = None, model_name: str = "gemini-1.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required. Set it in .env or pass it to constructor.")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)
        # Using a model configured for JSON output for extraction tasks
        self.json_model = genai.GenerativeModel(
            model_name,
            generation_config={"response_mime_type": "application/json"}
        )

    def generate(self, prompt: str, system_instruction: str = None) -> str:
        """Standard text generation."""
        if system_instruction:
            model = genai.GenerativeModel("gemini-1.5-flash", system_instruction=system_instruction)
        else:
            model = self.model
            
        response = model.generate_content(prompt)
        return response.text

    def generate_json(self, prompt: str) -> Any:
        """Generates structured JSON output."""
        response = self.json_model.generate_content(prompt)
        try:
            return json.loads(response.text)
        except json.JSONDecodeError:
            print(f"Failed to parse JSON: {response.text}")
            return {}

    def generate_stream(self, prompt: str, system_instruction: str = None):
        """Streaming text generation."""
        if system_instruction:
            model = genai.GenerativeModel("gemini-1.5-flash", system_instruction=system_instruction)
        else:
            model = self.model
            
        response = model.generate_content(prompt, stream=True)
        for chunk in response:
            yield chunk.text
