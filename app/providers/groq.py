import httpx

from app.providers.openai_compat import OpenAICompatProvider


class GroqProvider(OpenAICompatProvider):
    def __init__(self, base_url: str, api_key: str, client: httpx.AsyncClient):
        super().__init__("groq", base_url, api_key, client)
