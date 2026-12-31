"""The local model runtime: an interface, and Ollama over HTTP."""

from __future__ import annotations

import json
from typing import Protocol

import httpx
import numpy as np

from app.config import Settings

CONTEXT_TOKENS = 4096  # fits the longest prompt that app/prompts.py builds
MAX_ANSWER_TOKENS = 256
HEALTH_TIMEOUT_S = 10  # enough for a machine that is busy generating


class ModelUnavailable(Exception):
    """The runtime can't be used right now: not running, too slow, missing model, bad status."""


class ModelOutputError(Exception):
    """The model replied, but not with the JSON that was asked for."""


class ModelRuntime(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised row per text."""

    def generate_json(self, system: str, user: str, schema: dict) -> dict: ...

    def list_models(self) -> list[str]: ...


class OllamaRuntime:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self._chat_model = settings.chat_model
        self._embed_model = settings.embed_model
        self._client = httpx.Client(
            base_url=settings.ollama_url,
            timeout=settings.request_timeout_s,
            transport=transport,
            trust_env=False,  # a system-wide proxy must not see prompts meant for a local model
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        payload = {"model": self._embed_model, "input": texts}
        reply = self._call("POST", "/api/embed", model=self._embed_model, json=payload)
        try:
            vectors = np.asarray(reply["embeddings"], dtype=np.float32)
            if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
                raise ValueError("wrong shape")
        except (KeyError, TypeError, ValueError) as error:
            raise ModelUnavailable("The model runtime returned unusable embeddings.") from error
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def generate_json(self, system: str, user: str, schema: dict) -> dict:
        payload = {
            "model": self._chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": 7,
                "num_ctx": CONTEXT_TOKENS,
                "num_predict": MAX_ANSWER_TOKENS,
            },
        }
        reply = self._call("POST", "/api/chat", model=self._chat_model, json=payload)
        try:
            answer = json.loads(reply["message"]["content"])
        except (KeyError, TypeError, ValueError) as error:
            raise ModelOutputError("The model did not return JSON.") from error
        if not isinstance(answer, dict):
            raise ModelOutputError("The model did not return a JSON object.")
        return answer

    def list_models(self) -> list[str]:
        reply = self._call("GET", "/api/tags", timeout=HEALTH_TIMEOUT_S)
        try:
            return [model["name"] for model in reply["models"]]
        except (KeyError, TypeError) as error:
            raise ModelUnavailable("The model runtime returned an unusable model list.") from error

    def _call(self, method: str, path: str, model: str | None = None, **options) -> dict:
        """Turns every way the runtime can fail into ModelUnavailable."""
        try:
            response = self._client.request(method, path, **options)
        except httpx.TimeoutException as error:
            raise ModelUnavailable("The model runtime took too long to answer.") from error
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise ModelUnavailable(
                "The model runtime is not reachable. Start Ollama with `ollama serve`."
            ) from error
        if response.status_code == 404 and model:
            raise ModelUnavailable(f"The model is not installed. Run `ollama pull {model}`.")
        if response.is_error:
            raise ModelUnavailable(f"The model runtime failed with HTTP {response.status_code}.")
        try:
            return response.json()
        except ValueError as error:
            raise ModelUnavailable("The model runtime did not return JSON.") from error
