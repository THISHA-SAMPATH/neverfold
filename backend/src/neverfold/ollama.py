"""Ask a model that runs on this computer through Ollama."""

from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class _Message(BaseModel):
    content: str


class _Reply(BaseModel):
    message: _Message


class OllamaModel:
    """Patient text only ever goes to this computer."""

    def __init__(
        self,
        name: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 120,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if urlsplit(base_url).hostname not in LOCAL_HOSTS:
            raise ValueError("The model must run on this computer.")
        self._name = name
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._transport = transport

    async def __call__(self, system: str, user: str, schema: dict[str, Any]) -> str:
        body = {
            "model": self._name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema,
            "options": {"temperature": 0, "seed": 0, "num_predict": 800},
            "stream": False,
        }
        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, transport=self._transport
        ) as client:
            response = await client.post("/api/chat", json=body)
            response.raise_for_status()
        return _Reply.model_validate_json(response.content).message.content
