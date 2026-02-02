"""Tests for model adapters (structure only, no API calls)."""

import pytest
from llm_eval.models import (
    CohereModel,
    OpenAIModel,
    AnthropicModel,
    ModelResponse,
)


class TestModelResponse:
    def test_response_fields(self):
        r = ModelResponse(
            text="Hello",
            model="test",
            provider="mock",
            latency_ms=100.0,
            input_tokens=10,
            output_tokens=5,
        )
        assert r.text == "Hello"
        assert r.latency_ms == 100.0

    def test_default_tokens(self):
        r = ModelResponse(text="Hi", model="m", provider="p", latency_ms=0)
        assert r.input_tokens == 0
        assert r.output_tokens == 0


class TestCohereModel:
    def test_provider_name(self):
        m = CohereModel(api_key="test")
        assert m.provider == "cohere"
        assert m.model_name == "command-r-plus"

    def test_display_name(self):
        m = CohereModel(model="command-r", api_key="test")
        assert m.display_name == "cohere:command-r"

    def test_custom_model(self):
        m = CohereModel(model="command-r-08-2024", api_key="test")
        assert m.model_name == "command-r-08-2024"


class TestOpenAIModel:
    def test_provider_name(self):
        m = OpenAIModel(api_key="test")
        assert m.provider == "openai"
        assert m.model_name == "gpt-4o"

    def test_display_name(self):
        m = OpenAIModel(model="gpt-4o-mini", api_key="test")
        assert m.display_name == "openai:gpt-4o-mini"


class TestAnthropicModel:
    def test_provider_name(self):
        m = AnthropicModel(api_key="test")
        assert m.provider == "anthropic"

    def test_display_name(self):
        m = AnthropicModel(model="claude-sonnet-4-20250514", api_key="test")
        assert m.display_name == "anthropic:claude-sonnet-4-20250514"
