"""
Tests for the embedding service module.

Run with: python -m pytest tests/test_embeddings.py -v
"""

import pytest
import numpy as np
from src.astroph.embeddings import EmbeddingService
from src.astroph.models import Paper
from datetime import datetime


class TestEmbeddingService:
    """Test suite for EmbeddingService."""

    @pytest.fixture
    def sample_papers(self):
        """Create sample papers for testing."""
        return [
            Paper(
                arxiv_id="2401.00001",
                title="Black Hole Mergers in Dense Stellar Systems",
                abstract="We study the dynamics of black hole mergers...",
                paper_url="https://arxiv.org/abs/2401.00001",
                published=datetime.now(),
            ),
            Paper(
                arxiv_id="2401.00002",
                title="Exoplanet Detection via Transit Method",
                abstract="This paper presents a novel approach to detecting exoplanets...",
                paper_url="https://arxiv.org/abs/2401.00002",
                published=datetime.now(),
            ),
        ]

    @pytest.fixture
    def embedding_service_ollama(self):
        """Create an embedding service instance with Ollama."""
        return EmbeddingService(
            embedding_provider="ollama",
            model_name="nomic-embed-text",
        )

    def test_service_initialization(self, embedding_service_ollama):
        """Test that embedding service initializes correctly."""
        service = embedding_service_ollama
        assert service.embedding_provider == "ollama"
        assert service.model_name == "nomic-embed-text"
        assert service.index is None
        assert service.papers == []

    @pytest.mark.skipif(
        True,
        reason="Requires Ollama running locally - enable manually for integration tests",
    )
    def test_create_embedding_ollama(self, embedding_service_ollama):
        """Test creating embeddings with Ollama (requires Ollama running)."""
        text = "Black holes are fascinating objects"
        embedding = embedding_service_ollama.create_embedding(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape[0] == embedding_service_ollama.dimension
        assert embedding.dtype == np.float32

    @pytest.mark.skipif(
        True,
        reason="Requires Ollama running locally - enable manually for integration tests",
    )
    def test_build_index(self, embedding_service_ollama, sample_papers):
        """Test building FAISS index (requires Ollama running)."""
        service = embedding_service_ollama
        service.build_index(sample_papers)

        assert service.index is not None
        assert service.papers == sample_papers
        assert service.index.ntotal == len(sample_papers)

    @pytest.mark.skipif(
        True,
        reason="Requires Ollama running locally - enable manually for integration tests",
    )
    def test_search(self, embedding_service_ollama, sample_papers):
        """Test searching the index (requires Ollama running)."""
        service = embedding_service_ollama
        service.build_index(sample_papers)

        results = service.search("black holes and gravitational waves", k=2)

        assert isinstance(results, list)
        assert len(results) <= 2
        assert all(isinstance(paper, Paper) for paper, _ in results)
        assert all(isinstance(distance, float) for _, distance in results)

    def test_build_index_empty_papers(self, embedding_service_ollama):
        """Test that building index with empty papers raises error."""
        with pytest.raises(ValueError, match="Cannot build index with empty paper list"):
            embedding_service_ollama.build_index([])

    def test_search_without_index(self, embedding_service_ollama):
        """Test that searching without building index raises error."""
        with pytest.raises(RuntimeError, match="Index not built"):
            embedding_service_ollama.search("test query")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
