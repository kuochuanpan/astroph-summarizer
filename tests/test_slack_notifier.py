"""
Tests for the Slack notifier module.

Run with: python -m pytest tests/test_slack_notifier.py -v
"""

import pytest
import os
from src.astroph.slack_notifier import SlackNotifier
from src.astroph.models import FilteredPaper


class TestSlackNotifier:
    """Test suite for SlackNotifier."""

    @pytest.fixture
    def sample_filtered_papers(self):
        """Create sample filtered papers for testing."""
        return [
            FilteredPaper(
                title="Black Hole Mergers in Dense Stellar Systems",
                summary="This paper investigates black hole merger dynamics using N-body simulations.",
                paper_url="https://arxiv.org/abs/2401.00001",
            ),
            FilteredPaper(
                title="Gravitational Wave Detection Methods",
                summary="Novel approaches to detecting gravitational waves are presented.",
                paper_url="https://arxiv.org/abs/2401.00002",
            ),
        ]

    def test_initialization_with_env_vars(self, monkeypatch):
        """Test initialization with environment variables."""
        monkeypatch.setenv("SLACK_TOKEN", "xoxb-test-token")
        monkeypatch.setenv("SLACK_CHANNEL", "C123456")

        notifier = SlackNotifier()
        assert notifier.token == "xoxb-test-token"
        assert notifier.channel == "C123456"

    def test_initialization_with_params(self):
        """Test initialization with direct parameters."""
        notifier = SlackNotifier(token="xoxb-direct-token", channel="C789")
        assert notifier.token == "xoxb-direct-token"
        assert notifier.channel == "C789"

    def test_initialization_no_token(self, monkeypatch):
        """Test that missing token raises error."""
        monkeypatch.delenv("SLACK_TOKEN", raising=False)

        with pytest.raises(ValueError, match="SLACK_TOKEN not provided"):
            SlackNotifier()

    def test_format_message(self, sample_filtered_papers):
        """Test formatting papers into Slack message."""
        notifier = SlackNotifier(token="test-token")
        message = notifier.format_message(sample_filtered_papers, field="Gravitational Waves")

        assert "Recent ArXiv Papers in Gravitational Waves" in message
        assert "Black Hole Mergers" in message
        assert "Gravitational Wave Detection" in message
        assert "https://arxiv.org/abs/2401.00001" in message
        assert "Read Paper" in message

    def test_format_message_empty_papers(self):
        """Test formatting with no papers."""
        notifier = SlackNotifier(token="test-token")
        message = notifier.format_message([])

        assert "No relevant papers found" in message

    @pytest.mark.skipif(
        True,
        reason="Requires valid Slack token - enable manually for integration tests",
    )
    def test_post_papers_integration(self, sample_filtered_papers):
        """Integration test for posting to Slack (requires valid token)."""
        token = os.getenv("SLACK_TOKEN")
        channel = os.getenv("SLACK_CHANNEL")

        if not token or not channel:
            pytest.skip("SLACK_TOKEN and SLACK_CHANNEL required")

        notifier = SlackNotifier(token=token, channel=channel)
        success = notifier.post_papers(sample_filtered_papers, field="Test Run")

        assert success is True

    @pytest.mark.skipif(
        True,
        reason="Requires valid Slack token - enable manually for integration tests",
    )
    def test_test_connection(self):
        """Test Slack connection (requires valid token)."""
        token = os.getenv("SLACK_TOKEN")

        if not token:
            pytest.skip("SLACK_TOKEN required")

        notifier = SlackNotifier(token=token)
        success = notifier.test_connection()

        assert success is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
