"""
Tests for the ArXiv scraper module.

Run with: python -m pytest tests/test_arxiv_scraper.py -v
"""

import pytest
from src.astroph.arxiv_scraper import ArxivScraper
from src.astroph.models import Paper


class TestArxivScraper:
    """Test suite for ArxivScraper."""

    @pytest.fixture
    def scraper(self):
        """Create a scraper instance."""
        return ArxivScraper()

    def test_scraper_initialization(self, scraper):
        """Test that scraper initializes correctly."""
        assert scraper.target_url == "https://arxiv.org/list/astro-ph/recent"
        assert "User-Agent" in scraper.headers
        assert scraper.client is not None

    def test_scrape_paper_ids(self, scraper):
        """Test scraping paper IDs from the listing page."""
        paper_ids = scraper.scrape_paper_ids()

        assert isinstance(paper_ids, list)
        assert len(paper_ids) > 0, "Should find at least some papers"

        for paper_id in paper_ids:
            assert isinstance(paper_id, str)
            assert paper_id[0].isdigit(), "Paper ID should start with a digit"

    def test_fetch_paper_details(self, scraper):
        """Test fetching paper details from the API."""
        test_ids = ["2401.00001"]

        papers = scraper.fetch_paper_details(test_ids)

        assert isinstance(papers, list)
        if len(papers) > 0:
            paper = papers[0]
            assert isinstance(paper, Paper)
            assert paper.arxiv_id is not None
            assert paper.title is not None
            assert paper.abstract is not None
            assert paper.paper_url is not None

    def test_get_recent_papers(self, scraper):
        """Test the main method to get recent papers."""
        papers = scraper.get_recent_papers(max_papers=5)

        assert isinstance(papers, list)
        assert len(papers) <= 5

        for paper in papers:
            assert isinstance(paper, Paper)
            assert paper.arxiv_id
            assert paper.title
            assert paper.abstract
            assert str(paper.paper_url).startswith("http")

    def test_get_recent_papers_with_limit(self, scraper):
        """Test that max_papers limit is respected."""
        max_papers = 3
        papers = scraper.get_recent_papers(max_papers=max_papers)

        assert len(papers) <= max_papers


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
