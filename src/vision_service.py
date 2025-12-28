"""
Vision Analysis Service - Analyze meme images using OpenRouter VLM.
Uses z-ai/glm-4.6v model for image analysis.
"""
import base64
import httpx
from pathlib import Path
from typing import Optional

from src.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL


class VisionAnalysisService:
    """Service for analyzing images using vision-language models via OpenRouter."""
    
    # Available vision models on OpenRouter
    MODELS = {
        "glm-4.6v": "z-ai/glm-4.6v",  # Free multimodal model
        "gpt-4o": "openai/gpt-4o",
        "gpt-4o-mini": "openai/gpt-4o-mini",
    }
    
    DEFAULT_MODEL = "glm-4.6v"  # Free model
    
    def __init__(self, model: str = None):
        self.api_key = OPENROUTER_API_KEY
        self.base_url = OPENROUTER_BASE_URL
        
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in environment variables")
        
        # Resolve model name
        model_key = model or self.DEFAULT_MODEL
        self.model = self.MODELS.get(model_key, model_key)
    
    def _get_headers(self) -> dict:
        """Get headers for OpenRouter API requests."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "Meme Vision Analyzer"
        }
    
    def _encode_image(self, image_path: str) -> str:
        """Encode local image to base64."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _get_media_type(self, image_path: str) -> str:
        """Get media type from file extension."""
        ext = Path(image_path).suffix.lower()
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        return media_types.get(ext, "image/jpeg")
    
    def analyze_image(
        self,
        image_source: str,
        prompt: str = None,
        max_tokens: int = 1000
    ) -> str:
        """
        Analyze an image using vision-language model.
        
        Args:
            image_source: Local file path or URL to image
            prompt: Custom prompt for analysis (optional)
            max_tokens: Maximum tokens in response
            
        Returns:
            Text description of the image
        """
        # Default prompt for meme analysis
        if prompt is None:
            prompt = """Analyze this meme image in detail. Describe:
1. What is shown in the image (characters, objects, text, layout)
2. The visual style (photo, illustration, photoshop, AI-generated)
3. Any text or captions visible in the image
4. The apparent humor or meaning conveyed
5. Cultural references or context if recognizable

Be specific and descriptive for search indexing purposes."""
        
        # Build content array with text and image (as per OpenRouter docs)
        content = [
            {
                "type": "text",
                "text": prompt
            }
        ]
        
        # Add image to content
        if image_source.startswith(("http://", "https://")):
            # URL-based image
            content.append({
                "type": "image_url",
                "image_url": {"url": image_source}
            })
        else:
            # Local file - encode to base64 data URL
            base64_image = self._encode_image(image_source)
            media_type = self._get_media_type(image_source)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{base64_image}"
                }
            })
        
        # Build message
        messages = [
            {
                "role": "user",
                "content": content
            }
        ]
        
        # Make API request to OpenRouter
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers=self._get_headers(),
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens
                }
            )
            
            # Debug: print response if error
            if response.status_code != 200:
                print(f"API Error {response.status_code}: {response.text}")
                response.raise_for_status()
            
            data = response.json()
            return data["choices"][0]["message"]["content"]
    
    def analyze_meme(
        self,
        image_source: str,
        meme_name: str = None
    ) -> dict:
        """
        Analyze a meme image and return structured data.
        
        Args:
            image_source: Local file path or URL to meme image
            meme_name: Optional name of the meme for context
            
        Returns:
            Dict with 'description' and 'analyzed_with_model' keys
        """
        context = f"This is the meme '{meme_name}'. " if meme_name else ""
        
        prompt = f"""{context}Analyze this meme image comprehensively.

Provide your analysis in the following format:

DESCRIPTION: A detailed 2-3 sentence description of what the image shows.

VISUAL ELEMENTS: List the key visual elements (people, objects, text, etc.)

TEXT IN IMAGE: Any text or captions visible (or "None" if no text)

STYLE: The visual style (photoshop, AI-generated, photo manipulation, illustration, etc.)

HUMOR/MEANING: Brief explanation of the joke or cultural meaning.

Be thorough - this will be used for semantic search."""

        full_description = self.analyze_image(image_source, prompt)
        
        return {
            "image_description": full_description,
            "analyzed_with_model": self.model
        }


# Singleton instance cache
_vision_services = {}


def get_vision_service(model: str = None) -> VisionAnalysisService:
    """Get or create a vision service instance."""
    model_key = model or VisionAnalysisService.DEFAULT_MODEL
    if model_key not in _vision_services:
        _vision_services[model_key] = VisionAnalysisService(model=model)
    return _vision_services[model_key]
