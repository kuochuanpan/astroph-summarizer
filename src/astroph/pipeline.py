"""
Main pipeline orchestrating the entire paper summarization workflow.
"""

from typing import Optional, Literal
from .models import Paper, FilteredPaper, UserQuery
from .arxiv_scraper import ArxivScraper
from .embeddings import EmbeddingService
from .llm_filter import LLMFilter
from .slack_notifier import SlackNotifier


class PaperPipeline:
    """Orchestrates the complete workflow from scraping to Slack notification."""

    def __init__(
        self,
        embedding_provider: Literal["ollama", "openai"] = "ollama",
        embedding_model: str = "nomic-embed-text",
        llm_provider: Literal["openai", "ollama"] = "openai",
        llm_model: str = "gpt-4o-mini",
        slack_token: Optional[str] = None,
        slack_channel: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434/v1",
    ):
        """
        Initialize the pipeline with all components.

        Args:
            embedding_provider: Provider for embeddings ("ollama" or "openai").
            embedding_model: Model name for embeddings.
            llm_provider: Provider for LLM filtering ("openai" or "ollama").
            llm_model: Model name for LLM.
            slack_token: Slack bot token (optional).
            slack_channel: Slack channel ID (optional).
            ollama_base_url: Base URL for Ollama API (with /v1 suffix).
        """
        self.scraper = ArxivScraper()
        self.embedding_service = EmbeddingService(
            embedding_provider=embedding_provider,
            model_name=embedding_model,
        )
        self.llm_filter = LLMFilter(
            llm_provider=llm_provider,
            model_name=llm_model,
            ollama_base_url=ollama_base_url,
        )
        self.slack_notifier = SlackNotifier(
            token=slack_token,
            channel=slack_channel,
        )

        self.papers: list[Paper] = []
        self.filtered_papers: list[FilteredPaper] = []

    def run(
        self,
        user_query: UserQuery,
        use_rag: bool = True,
        post_to_slack: bool = True,
        save_to_json: Optional[str] = None,
    ) -> list[FilteredPaper]:
        """
        Run the complete pipeline.

        Args:
            user_query: User's research interests and filtering criteria.
            use_rag: Whether to use RAG (FAISS) for initial filtering.
            post_to_slack: Whether to post results to Slack.
            save_to_json: Path to save results as JSON (optional).

        Returns:
            List of filtered papers with summaries.
        """
        print("Step 1: Scraping recent papers from arXiv...")
        self.papers = self.scraper.get_recent_papers()
        print(f"Found {len(self.papers)} papers")

        if not self.papers:
            print("No papers found. Exiting.")
            return []

        papers_to_filter = self.papers

        if use_rag and len(self.papers) > user_query.max_papers:
            print("\nStep 2: Building RAG index and filtering with embeddings...")
            self.embedding_service.build_index(self.papers)

            query_text = user_query.field
            if user_query.keywords:
                query_text += " " + " ".join(user_query.keywords)

            rag_results = self.embedding_service.search(
                query_text,
                k=min(user_query.max_papers * 2, len(self.papers)),
            )

            papers_to_filter = [paper for paper, _ in rag_results]
            print(f"RAG filtered to {len(papers_to_filter)} candidate papers")

        print("\nStep 3: Using LLM to filter and summarize papers...")
        self.filtered_papers = self.llm_filter.filter_papers(papers_to_filter, user_query)
        print(f"LLM selected {len(self.filtered_papers)} relevant papers")

        if save_to_json:
            print(f"\nStep 4: Saving results to {save_to_json}...")
            self._save_to_json(save_to_json)

        if post_to_slack and self.filtered_papers:
            print("\nStep 5: Posting to Slack...")
            success = self.slack_notifier.post_papers(
                self.filtered_papers,
                field=user_query.field,
            )
            if success:
                print("Successfully posted to Slack!")
            else:
                print("Failed to post to Slack")

        return self.filtered_papers

    def _save_to_json(self, filepath: str) -> None:
        """Save filtered papers to JSON file."""
        import json

        data = [paper.model_dump(mode='json') for paper in self.filtered_papers]
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def save_rag_index(self, index_path: str, papers_path: str) -> None:
        """
        Save the RAG index and papers for reuse.

        Args:
            index_path: Path to save FAISS index.
            papers_path: Path to save papers JSON.
        """
        if not self.papers:
            raise RuntimeError("No papers to save. Run the pipeline first.")

        if self.embedding_service.index is None:
            print("Building index before saving...")
            self.embedding_service.build_index(self.papers)

        self.embedding_service.save_index(index_path, papers_path)
        print(f"Saved index to {index_path} and papers to {papers_path}")

    def load_rag_index(self, index_path: str, papers_path: str) -> None:
        """
        Load a previously saved RAG index.

        Args:
            index_path: Path to FAISS index file.
            papers_path: Path to papers JSON file.
        """
        self.embedding_service.load_index(index_path, papers_path)
        self.papers = self.embedding_service.papers
        print(f"Loaded {len(self.papers)} papers from saved index")
