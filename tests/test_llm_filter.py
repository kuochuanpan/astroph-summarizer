"""
Tests for the LLM filter module.

Run with: python -m pytest tests/test_llm_filter.py -v
"""

import pytest
from src.astroph.llm_filter import LLMFilter
from src.astroph.models import Paper, FilteredPaper, UserQuery
from datetime import datetime


class TestLLMFilter:
    """Test suite for LLMFilter."""

    @pytest.fixture
    def sample_papers(self):
        """Create sample papers for testing."""
        return [
            Paper(
                arxiv_id="2401.00001",
                title="Black Hole Mergers in Dense Stellar Systems",
                abstract="We study the dynamics of black hole mergers in dense stellar systems...",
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
    def user_query(self):
        """Create a sample user query."""
        return UserQuery(
            field="gravitational wave astronomy",
            keywords=["black holes", "mergers"],
            max_papers=5,
        )

    def test_llm_filter_initialization(self):
        """Test LLM filter initialization with different providers."""
        filter_openai = LLMFilter(llm_provider="openai", model_name="gpt-4o-mini")
        assert filter_openai.llm_provider == "openai"
        assert filter_openai.model_name == "gpt-4o-mini"

        filter_ollama = LLMFilter(llm_provider="ollama", model_name="llama3")
        assert filter_ollama.llm_provider == "ollama"
        assert filter_ollama.model_name == "llama3"

    def test_invalid_provider(self):
        """Test that invalid provider raises error."""
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            LLMFilter(llm_provider="invalid")

    def test_format_papers_for_llm(self, sample_papers):
        """Test formatting papers for LLM input."""
        llm_filter = LLMFilter()
        formatted = llm_filter._format_papers_for_llm(sample_papers)

        assert isinstance(formatted, str)
        assert "Black Hole Mergers" in formatted
        assert "Exoplanet Detection" in formatted
        assert "Paper 1:" in formatted
        assert "Paper 2:" in formatted

    def test_build_prompt(self, user_query):
        """Test building the LLM prompt."""
        llm_filter = LLMFilter()
        papers_text = "Paper 1:\nTitle: Test\nAbstract: Test abstract"
        prompt = llm_filter._build_prompt(user_query, papers_text)

        assert isinstance(prompt, str)
        assert user_query.field in prompt
        assert "black holes" in prompt
        assert "mergers" in prompt

    @pytest.mark.skipif(
        True,
        reason="Requires OpenAI API key - enable manually for integration tests",
    )
    def test_filter_papers_integration(self, sample_papers, user_query):
        """Integration test for filtering papers (requires OpenAI API)."""
        llm_filter = LLMFilter(llm_provider="openai", model_name="gpt-4o-mini")
        results = llm_filter.filter_papers(sample_papers, user_query)

        assert isinstance(results, list)
        assert len(results) <= user_query.max_papers
        for paper in results:
            assert isinstance(paper, FilteredPaper)
            assert paper.title
            assert paper.summary
            assert len(paper.summary.split()) >= 5  # At least a sentence


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
