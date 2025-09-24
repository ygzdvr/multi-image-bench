"""Model configuration and supported models for multi-image benchmarking."""

import dataclasses
from typing import List, Dict, Any
from enum import Enum


class ModelProvider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OPENROUTER = "openrouter"


@dataclasses.dataclass
class ModelConfig:
    """Configuration for a specific model."""
    model_id: str
    provider: ModelProvider
    max_images: int = 10  # Maximum number of images the model can handle
    supports_vision: bool = True
    max_tokens: int = 4000

    def __post_init__(self):
        if not self.supports_vision:
            raise ValueError(f"Model {self.model_id} does not support vision tasks")


# Supported models for multi-image benchmarking
SUPPORTED_MODELS = {
    # OpenAI models
    "gpt-4o": ModelConfig(
        model_id="gpt-4o",
        provider=ModelProvider.OPENAI,
        max_images=10,
        max_tokens=4000
    ),
    "gpt-4o-mini": ModelConfig(
        model_id="gpt-4o-mini",
        provider=ModelProvider.OPENAI,
        max_images=10,
        max_tokens=4000
    ),
    "gpt-4-turbo": ModelConfig(
        model_id="gpt-4-turbo",
        provider=ModelProvider.OPENAI,
        max_images=10,
        max_tokens=4000
    ),
    # Note: GPT-5 and GPT-5-mini may not be available yet
    "gpt-5": ModelConfig(
        model_id="gpt-5",
        provider=ModelProvider.OPENAI,
        max_images=10,
        max_tokens=8000
    ),
    "gpt-5-mini": ModelConfig(
        model_id="gpt-5-mini",
        provider=ModelProvider.OPENAI,
        max_images=10,
        max_tokens=4000
    ),

    # Anthropic models
    "claude-3-opus-20240229": ModelConfig(
        model_id="claude-3-opus-20240229",
        provider=ModelProvider.ANTHROPIC,
        max_images=5,
        max_tokens=4000
    ),
    "claude-3-sonnet-20240229": ModelConfig(
        model_id="claude-3-sonnet-20240229",
        provider=ModelProvider.ANTHROPIC,
        max_images=5,
        max_tokens=4000
    ),
    "claude-3-haiku-20240307": ModelConfig(
        model_id="claude-3-haiku-20240307",
        provider=ModelProvider.ANTHROPIC,
        max_images=5,
        max_tokens=4000
    ),
    "claude-3-5-sonnet-20241022": ModelConfig(
        model_id="claude-3-5-sonnet-20241022",
        provider=ModelProvider.ANTHROPIC,
        max_images=5,
        max_tokens=4000
    ),

    # Google models
    "gemini-1.5-pro": ModelConfig(
        model_id="gemini-1.5-pro",
        provider=ModelProvider.GOOGLE,
        max_images=10,
        max_tokens=4000
    ),
    "gemini-1.5-flash": ModelConfig(
        model_id="gemini-1.5-flash",
        provider=ModelProvider.GOOGLE,
        max_images=10,
        max_tokens=4000
    ),

    # OpenRouter vision models
    # Qwen VL models
    "qwen/qwen-vl-max": ModelConfig(
        model_id="qwen/qwen-vl-max",
        provider=ModelProvider.OPENROUTER,
        max_images=8,
        max_tokens=4000
    ),
    "qwen/qwen2-vl-72b-instruct": ModelConfig(
        model_id="qwen/qwen2-vl-72b-instruct",
        provider=ModelProvider.OPENROUTER,
        max_images=8,
        max_tokens=4000
    ),

    # Meta Llama Vision models
    "meta-llama/llama-3.2-11b-vision-instruct": ModelConfig(
        model_id="meta-llama/llama-3.2-11b-vision-instruct",
        provider=ModelProvider.OPENROUTER,
        max_images=5,
        max_tokens=4000
    ),
    "meta-llama/llama-3.2-90b-vision-instruct": ModelConfig(
        model_id="meta-llama/llama-3.2-90b-vision-instruct",
        provider=ModelProvider.OPENROUTER,
        max_images=5,
        max_tokens=4000
    ),

    # OpenAI models via OpenRouter
    "openai/gpt-4o": ModelConfig(
        model_id="openai/gpt-4o",
        provider=ModelProvider.OPENROUTER,
        max_images=10,
        max_tokens=4000
    ),
    "openai/gpt-4o-mini": ModelConfig(
        model_id="openai/gpt-4o-mini",
        provider=ModelProvider.OPENROUTER,
        max_images=10,
        max_tokens=4000
    ),
    "openai/gpt-4-vision-preview": ModelConfig(
        model_id="openai/gpt-4-vision-preview",
        provider=ModelProvider.OPENROUTER,
        max_images=10,
        max_tokens=4000
    ),

    # Anthropic models via OpenRouter
    "anthropic/claude-3.5-sonnet": ModelConfig(
        model_id="anthropic/claude-3.5-sonnet",
        provider=ModelProvider.OPENROUTER,
        max_images=5,
        max_tokens=4000
    ),
    "anthropic/claude-3-opus": ModelConfig(
        model_id="anthropic/claude-3-opus",
        provider=ModelProvider.OPENROUTER,
        max_images=5,
        max_tokens=4000
    ),

    # Google models via OpenRouter
    "google/gemini-pro-vision": ModelConfig(
        model_id="google/gemini-pro-vision",
        provider=ModelProvider.OPENROUTER,
        max_images=8,
        max_tokens=4000
    ),
    "google/gemini-flash-1.5": ModelConfig(
        model_id="google/gemini-flash-1.5",
        provider=ModelProvider.OPENROUTER,
        max_images=8,
        max_tokens=4000
    ),

    # Other multimodal models
    "mistralai/pixtral-12b": ModelConfig(
        model_id="mistralai/pixtral-12b",
        provider=ModelProvider.OPENROUTER,
        max_images=5,
        max_tokens=4000
    ),
}


def get_available_models() -> List[str]:
    """Get list of available model IDs."""
    return list(SUPPORTED_MODELS.keys())


def get_model_config(model_id: str) -> ModelConfig:
    """Get configuration for a specific model."""
    if model_id not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_id}. Available models: {get_available_models()}")
    return SUPPORTED_MODELS[model_id]


def filter_models_by_provider(provider: ModelProvider) -> List[str]:
    """Filter models by provider."""
    return [
        model_id for model_id, config in SUPPORTED_MODELS.items()
        if config.provider == provider
    ]


def validate_model_for_images(model_id: str, num_images: int) -> bool:
    """Check if a model can handle the given number of images."""
    config = get_model_config(model_id)
    return num_images <= config.max_images