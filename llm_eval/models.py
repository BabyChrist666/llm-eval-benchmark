"""Model provider adapters with unified interface."""

import os
import time
import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelResponse:
    """Standardized response from any model provider."""
    text: str
    model: str
    provider: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    metadata: dict = field(default_factory=dict)


class BaseModel(ABC):
    """Abstract model adapter."""

    @property
    @abstractmethod
    def provider(self) -> str:
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        pass

    @property
    def display_name(self) -> str:
        return f"{self.provider}:{self.model_name}"


class CohereModel(BaseModel):
    """Cohere Command R+ adapter."""

    def __init__(
        self,
        model: str = "command-r-plus",
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
    ):
        self._model = model
        self._api_key = api_key or os.environ.get("COHERE_API_KEY")
        self._max_tokens = max_tokens
        self._client = None

    @property
    def provider(self) -> str:
        return "cohere"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self):
        if self._client is None:
            import cohere
            self._client = cohere.Client(self._api_key)
        return self._client

    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        client = self._get_client()
        start = time.perf_counter()

        response = await asyncio.to_thread(
            client.chat,
            message=prompt,
            model=self._model,
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
        )

        latency = (time.perf_counter() - start) * 1000

        return ModelResponse(
            text=response.text,
            model=self._model,
            provider="cohere",
            latency_ms=latency,
            metadata={
                "finish_reason": response.finish_reason
                if hasattr(response, "finish_reason")
                else None,
            },
        )


class OpenAIModel(BaseModel):
    """OpenAI GPT adapter."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
    ):
        self._model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._max_tokens = max_tokens
        self._client = None

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        client = self._get_client()
        start = time.perf_counter()

        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
        )

        latency = (time.perf_counter() - start) * 1000
        choice = response.choices[0]

        return ModelResponse(
            text=choice.message.content or "",
            model=self._model,
            provider="openai",
            latency_ms=latency,
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )


class AnthropicModel(BaseModel):
    """Anthropic Claude adapter."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
    ):
        self._model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._max_tokens = max_tokens
        self._client = None

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        client = self._get_client()
        start = time.perf_counter()

        response = await asyncio.to_thread(
            client.messages.create,
            model=self._model,
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
            messages=[{"role": "user", "content": prompt}],
        )

        latency = (time.perf_counter() - start) * 1000

        text = ""
        for block in response.content:
            if hasattr(block, "text"):
                text += block.text

        return ModelResponse(
            text=text,
            model=self._model,
            provider="anthropic",
            latency_ms=latency,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
