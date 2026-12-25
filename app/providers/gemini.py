import httpx

from app.providers.openai_compat import OpenAICompatProvider


class GeminiProvider(OpenAICompatProvider):
    """Gemini via Google's OpenAI-compatibility endpoint.

    Its tool-call quirks (missing ids/indexes, finish_reason) are repaired by the
    shared normalizer in app/providers/normalize.py.
    """

    def __init__(self, base_url: str, api_key: str, client: httpx.AsyncClient):
        super().__init__("gemini", base_url, api_key, client)
