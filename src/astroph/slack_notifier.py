"""
Slack notification service for posting paper summaries.
"""

import os
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from .models import FilteredPaper


class SlackNotifier:
    """Posts paper summaries to Slack channels."""

    def __init__(self, token: str = None, channel: str = None):
        """
        Initialize Slack notifier.

        Args:
            token: Slack bot token (if None, reads from SLACK_TOKEN env var).
            channel: Default Slack channel ID (if None, reads from SLACK_CHANNEL env var).
        """
        self.token = token or os.getenv("SLACK_TOKEN")
        self.channel = channel or os.getenv("SLACK_CHANNEL")

        if not self.token:
            raise ValueError("SLACK_TOKEN not provided and not found in environment variables")

        self.client = WebClient(token=self.token)

    def format_message(self, papers: list[FilteredPaper], field: str = None) -> str:
        """
        Format filtered papers into a Slack message.

        Args:
            papers: List of filtered papers with summaries.
            field: Research field (optional, for header).

        Returns:
            Formatted message string.
        """
        if not papers:
            return "No relevant papers found for your research interests."

        header = "Recent ArXiv Papers"
        if field:
            header += f" in {field}"

        message_parts = [f"*{header}*\n"]

        for i, paper in enumerate(papers, 1):
            message_parts.append(
                f"{i}. *{paper.title}*\n"
                f"   {paper.summary}\n"
                f"   <{paper.paper_url}|Read Paper>\n"
            )

        return "\n".join(message_parts)

    def post_papers(
        self, papers: list[FilteredPaper], channel: str = None, field: str = None
    ) -> bool:
        """
        Post papers to Slack channel.

        Args:
            papers: List of filtered papers to post.
            channel: Slack channel ID (uses default if None).
            field: Research field for the header.

        Returns:
            True if successful, False otherwise.
        """
        target_channel = channel or self.channel

        if not target_channel:
            raise ValueError("No Slack channel specified")

        message = self.format_message(papers, field)

        try:
            response = self.client.chat_postMessage(channel=target_channel, text=message)
            return response["ok"]
        except SlackApiError as e:
            print(f"Failed to post to Slack: {e.response['error']}")
            return False

    def test_connection(self) -> bool:
        """
        Test Slack API connection.

        Returns:
            True if connection successful, False otherwise.
        """
        try:
            response = self.client.auth_test()
            return response["ok"]
        except SlackApiError as e:
            print(f"Connection test failed: {e.response['error']}")
            return False
