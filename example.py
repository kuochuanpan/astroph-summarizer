#!/usr/bin/env python3
"""
Example usage of individual modules for testing and development.
"""

from dotenv import load_dotenv
from src.astroph.arxiv_scraper import ArxivScraper
from src.astroph.embeddings import EmbeddingService
from src.astroph.llm_filter import LLMFilter
from src.astroph.slack_notifier import SlackNotifier
from src.astroph.models import UserQuery

load_dotenv()


def example_arxiv_scraper():
    """Example: Test ArXiv scraper only."""
    print("=" * 60)
    print("Example 1: ArXiv Scraper")
    print("=" * 60)

    scraper = ArxivScraper()
    papers = scraper.get_recent_papers(max_papers=5)

    print(f"\nFound {len(papers)} papers:\n")
    for i, paper in enumerate(papers, 1):
        print(f"{i}. {paper.title}")
        print(f"   Published: {paper.published.strftime('%Y-%m-%d')}")
        print(f"   URL: {paper.paper_url}")
        print()


def example_embeddings():
    """Example: Test embeddings and FAISS search."""
    print("=" * 60)
    print("Example 2: Embeddings and FAISS Search")
    print("=" * 60)

    scraper = ArxivScraper()
    papers = scraper.get_recent_papers(max_papers=10)

    print("\nBuilding embeddings index...")
    embedding_service = EmbeddingService(
        embedding_provider="ollama",
        model_name="nomic-embed-text",
    )
    embedding_service.build_index(papers)

    query = "black hole mergers and gravitational waves"
    print(f"\nSearching for: '{query}'")

    results = embedding_service.search(query, k=5)

    print(f"\nTop {len(results)} results:\n")
    for i, (paper, distance) in enumerate(results, 1):
        print(f"{i}. {paper.title}")
        print(f"   Distance: {distance:.4f}")
        print(f"   URL: {paper.paper_url}")
        print()


def example_llm_filter():
    """Example: Test LLM filtering."""
    print("=" * 60)
    print("Example 3: LLM Filter")
    print("=" * 60)

    scraper = ArxivScraper()
    papers = scraper.get_recent_papers(max_papers=10)

    print("\nFiltering papers with LLM...")
    llm_filter = LLMFilter(llm_provider="openai", model_name="gpt-4o-mini")

    user_query = UserQuery(
        field="gravitational wave astronomy",
        keywords=["LIGO", "black holes"],
        max_papers=5,
    )

    filtered_papers = llm_filter.filter_papers(papers, user_query)

    print(f"\nFound {len(filtered_papers)} relevant papers:\n")
    for i, paper in enumerate(filtered_papers, 1):
        print(f"{i}. {paper.title}")
        print(f"   Summary: {paper.summary}")
        print(f"   URL: {paper.paper_url}")
        print()


def example_slack_notifier():
    """Example: Test Slack notifier."""
    print("=" * 60)
    print("Example 4: Slack Notifier")
    print("=" * 60)

    from src.astroph.models import FilteredPaper

    notifier = SlackNotifier()

    print("\nTesting Slack connection...")
    if notifier.test_connection():
        print("Connection successful!")
    else:
        print("Connection failed!")
        return

    test_papers = [
        FilteredPaper(
            title="Black Hole Mergers in Dense Stellar Systems",
            summary="This paper investigates the dynamics of black hole mergers using N-body simulations.",
            paper_url="https://arxiv.org/abs/2401.00001",
        ),
        FilteredPaper(
            title="Novel Exoplanet Detection Methods",
            summary="A new approach combining transit and radial velocity methods for detecting exoplanets.",
            paper_url="https://arxiv.org/abs/2401.00002",
        ),
    ]

    print("\nPosting test message to Slack...")
    success = notifier.post_papers(test_papers, field="Test - Astrophysics")

    if success:
        print("Successfully posted to Slack!")
    else:
        print("Failed to post to Slack")


if __name__ == "__main__":
    import sys

    examples = {
        "1": ("ArXiv Scraper", example_arxiv_scraper),
        "2": ("Embeddings/FAISS", example_embeddings),
        "3": ("LLM Filter", example_llm_filter),
        "4": ("Slack Notifier", example_slack_notifier),
    }

    if len(sys.argv) > 1:
        choice = sys.argv[1]
        if choice in examples:
            examples[choice][1]()
        else:
            print("Invalid choice")
    else:
        print("\nAvailable examples:")
        for key, (name, _) in examples.items():
            print(f"  {key}. {name}")
        print("\nUsage: python example.py [1-4]")
