"""
Embedding service using FAISS and nomic-embed for RAG.
"""

import json
import numpy as np
import faiss
from pathlib import Path
from typing import Optional, Literal
from .models import Paper


class EmbeddingService:
    """Manages embeddings and FAISS index for paper retrieval."""

    def __init__(
        self,
        embedding_provider: Literal["ollama", "openai"] = "ollama",
        model_name: str = "nomic-embed-text",
        dimension: int = 768,
    ):
        """
        Initialize the embedding service.

        Args:
            embedding_provider: Which service to use for embeddings ("ollama" or "openai").
            model_name: Name of the embedding model.
            dimension: Dimension of the embeddings.
        """
        self.embedding_provider = embedding_provider
        self.model_name = model_name
        self.dimension = dimension
        self.index: Optional[faiss.Index] = None
        self.papers: list[Paper] = []

    def create_embedding(self, text: str) -> np.ndarray:
        """
        Create an embedding for the given text.

        Args:
            text: Text to embed.

        Returns:
            Numpy array of the embedding vector.
        """
        if self.embedding_provider == "ollama":
            return self._create_embedding_ollama(text)
        elif self.embedding_provider == "openai":
            return self._create_embedding_openai(text)
        else:
            raise ValueError(f"Unknown embedding provider: {self.embedding_provider}")

    def _create_embedding_ollama(self, text: str) -> np.ndarray:
        """Create embedding using Ollama."""
        import requests

        response = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": self.model_name, "prompt": text},
        )
        response.raise_for_status()
        embedding = response.json()["embedding"]
        return np.array(embedding, dtype=np.float32)

    def _create_embedding_openai(self, text: str) -> np.ndarray:
        """Create embedding using OpenAI."""
        from openai import OpenAI

        client = OpenAI()
        response = client.embeddings.create(input=text, model=self.model_name)
        embedding = response.data[0].embedding
        return np.array(embedding, dtype=np.float32)

    def build_index(self, papers: list[Paper]) -> None:
        """
        Build FAISS index from papers.

        Args:
            papers: List of Paper objects to index.
        """
        self.papers = papers

        if not papers:
            raise ValueError("Cannot build index with empty paper list")

        embeddings = []
        for paper in papers:
            combined_text = f"{paper.title}\n\n{paper.abstract}"
            embedding = self.create_embedding(combined_text)
            embeddings.append(embedding)

        embeddings_array = np.array(embeddings, dtype=np.float32)

        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings_array)

    def search(self, query: str, k: int = 10) -> list[tuple[Paper, float]]:
        """
        Search for papers similar to the query.

        Args:
            query: Search query text.
            k: Number of results to return.

        Returns:
            List of tuples (Paper, distance) sorted by relevance.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_embedding = self.create_embedding(query)
        query_embedding = query_embedding.reshape(1, -1)

        distances, indices = self.index.search(query_embedding, k)

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.papers):
                results.append((self.papers[idx], float(distance)))

        return results

    def save_index(self, index_path: str, papers_path: str) -> None:
        """
        Save FAISS index and papers to disk.

        Args:
            index_path: Path to save the FAISS index.
            papers_path: Path to save the papers JSON.
        """
        if self.index is None:
            raise RuntimeError("No index to save")

        faiss.write_index(self.index, index_path)

        papers_data = [paper.model_dump(mode='json') for paper in self.papers]
        with open(papers_path, "w") as f:
            json.dump(papers_data, f, indent=2)

    def load_index(self, index_path: str, papers_path: str) -> None:
        """
        Load FAISS index and papers from disk.

        Args:
            index_path: Path to the FAISS index file.
            papers_path: Path to the papers JSON file.
        """
        self.index = faiss.read_index(index_path)

        with open(papers_path, "r") as f:
            papers_data = json.load(f)
            self.papers = [Paper(**paper) for paper in papers_data]
