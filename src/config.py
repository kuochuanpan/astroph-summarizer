"""
Configuration management for the astrophysics paper summarizer.
"""

import os
from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class Config(BaseSettings):
    """Application configuration loaded from environment variables."""

    slack_token: Optional[str] = Field(default=None, description="Slack bot token")
    slack_channel: Optional[str] = Field(default=None, description="Default Slack channel ID")

    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key")
    gemini_api_key: Optional[str] = Field(default=None, description="Google Gemini API key")

    embedding_provider: Literal["ollama", "openai"] = Field(
        default="ollama",
        description="Provider for embeddings",
    )
    embedding_model: str = Field(
        default="nomic-embed-text",
        description="Model name for embeddings",
    )

    llm_provider: Literal["openai", "ollama"] = Field(
        default="ollama",
        description="Provider for LLM filtering",
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="Model name for LLM",
    )

    arxiv_url: str = Field(
        default="https://arxiv.org/list/astro-ph/recent",
        description="ArXiv listing URL",
    )

    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server base URL",
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


def load_config() -> Config:
    """Load configuration from environment variables and .env file."""
    return Config()
