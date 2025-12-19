"""
Tests for the main pipeline module.

Run with: python -m pytest tests/test_pipeline.py -v
"""

import pytest
from src.astroph.pipeline import PaperPipeline
from src.astroph.models import UserQuery


class TestPaperPipeline:
    """Test suite for PaperPipeline."""

    @pytest.fixture
    def pipeline(self):
        """Create a pipeline instance for testing."""
        return PaperPipeline(
            embedding_provider="ollama",
            embedding_model="nomic-embed-text",
            llm_provider="openai",
            llm_model="gpt-4o-mini",
        )

    @pytest.fixture
    def user_query(self):
        """Create a sample user query."""
        return UserQuery(
            field="exoplanet detection",
            keywords=["transit", "radial velocity"],
            max_papers=5,
        )

    def test_pipeline_initialization(self, pipeline):
        """Test that pipeline initializes all components."""
        assert pipeline.scraper is not None
        assert pipeline.embedding_service is not None
        assert pipeline.llm_filter is not None
        assert pipeline.slack_notifier is not None
        assert pipeline.papers == []
        assert pipeline.filtered_papers == []

    def test_pipeline_initialization_with_tokens(self):
        """Test pipeline initialization with Slack credentials."""
        pipeline = PaperPipeline(
            slack_token="xoxb-test-token",
            slack_channel="C123456",
        )
        assert pipeline.slack_notifier.token == "xoxb-test-token"
        assert pipeline.slack_notifier.channel == "C123456"

    @pytest.mark.skipif(
        True,
        reason="Full integration test - requires all services running",
    )
    def test_run_full_pipeline(self, pipeline, user_query):
        """Full integration test (requires all services)."""
        results = pipeline.run(
            user_query=user_query,
            use_rag=True,
            post_to_slack=False,
        )

        assert isinstance(results, list)
        assert len(results) <= user_query.max_papers

    def test_save_to_json(self, pipeline, tmp_path):
        """Test saving results to JSON."""
        from src.astroph.models import FilteredPaper

        pipeline.filtered_papers = [
            FilteredPaper(
                title="Test Paper",
                summary="This is a test summary.",
                paper_url="https://arxiv.org/abs/2401.00001",
            )
        ]

        json_path = tmp_path / "results.json"
        pipeline._save_to_json(str(json_path))

        assert json_path.exists()

        import json
        with open(json_path) as f:
            data = json.load(f)

        assert len(data) == 1
        assert data[0]["title"] == "Test Paper"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
