"""
ArXiv scraper for fetching recent astrophysics papers.
"""

import arxiv
import requests
from bs4 import BeautifulSoup
from typing import Optional
from .models import Paper


class ArxivScraper:
    """Scrapes recent papers from arXiv astro-ph category."""

    def __init__(self, target_url: str = "https://arxiv.org/list/astro-ph/recent"):
        self.target_url = target_url
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
        }
        self.client = arxiv.Client()

    def scrape_paper_ids(self) -> list[str]:
        """
        Scrapes paper IDs from the recent astro-ph listing page.

        Returns:
            List of arXiv paper IDs.
        """
        response = requests.get(self.target_url, headers=self.headers)

        if response.status_code != 200:
            raise RuntimeError(f"Failed to load page: {response.status_code}")

        soup = BeautifulSoup(response.content, "html.parser")

        paper_ids = []
        seen_ids = set()

        for link in soup.find_all("a", href=True):
            href = link["href"]
            if href.startswith("/abs/"):
                p_id = href.split("/abs/")[-1]

                if p_id and p_id[0].isdigit() and p_id not in seen_ids:
                    paper_ids.append(p_id)
                    seen_ids.add(p_id)

        return paper_ids

    def fetch_paper_details(self, paper_ids: list[str], batch_size: int = 50) -> list[Paper]:
        """
        Fetches detailed metadata for papers using the arXiv API.

        Args:
            paper_ids: List of arXiv paper IDs.
            batch_size: Number of papers to fetch per batch.

        Returns:
            List of Paper objects with complete metadata.
        """
        all_results = []

        for i in range(0, len(paper_ids), batch_size):
            batch_ids = paper_ids[i : i + batch_size]
            search = arxiv.Search(id_list=batch_ids, max_results=len(batch_ids))

            try:
                results = list(self.client.results(search))
                all_results.extend(results)
            except Exception as e:
                print(f"Error fetching batch {i}: {e}")

        results_map = {r.get_short_id().split("v")[0]: r for r in all_results}

        papers = []
        for pid in paper_ids:
            clean_pid = pid.split("v")[0]
            paper = results_map.get(clean_pid)

            if paper:
                papers.append(
                    Paper(
                        arxiv_id=clean_pid,
                        title=paper.title,
                        abstract=paper.summary,
                        paper_url=paper.entry_id,
                        published=paper.published,
                        authors=[author.name for author in paper.authors],
                    )
                )

        return papers

    def get_recent_papers(self, max_papers: Optional[int] = None) -> list[Paper]:
        """
        Main method to fetch recent astro-ph papers.

        Args:
            max_papers: Maximum number of papers to return (None for all).

        Returns:
            List of Paper objects.
        """
        paper_ids = self.scrape_paper_ids()

        if not paper_ids:
            print("Found 0 papers. Check your internet connection or the URL.")
            return []

        if max_papers:
            paper_ids = paper_ids[:max_papers]

        papers = self.fetch_paper_details(paper_ids)
        return papers
