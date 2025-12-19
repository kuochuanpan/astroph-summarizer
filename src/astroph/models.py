"""
Data models for the astrophysics paper summarizer.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, HttpUrl, field_serializer


class Paper(BaseModel):
    """Represents an arXiv paper with its metadata."""

    arxiv_id: str = Field(..., description="ArXiv paper ID")
    title: str = Field(..., description="Paper title")
    abstract: str = Field(..., description="Paper abstract")
    paper_url: HttpUrl = Field(..., description="Link to the paper")
    published: datetime = Field(..., description="Publication date")
    authors: Optional[list[str]] = Field(default=None, description="List of authors")

    @field_serializer('published')
    def serialize_published(self, value: datetime) -> str:
        """Serialize datetime to ISO format string."""
        return value.isoformat()


class FilteredPaper(BaseModel):
    """Represents a filtered paper with LLM-generated summary."""

    title: str = Field(..., description="Paper title")
    summary: str = Field(..., description="1-3 sentence summary of the paper")
    paper_url: HttpUrl = Field(..., description="Link to the paper")
    relevance_score: Optional[float] = Field(default=None, description="Relevance score (0-1)")


class UserQuery(BaseModel):
    """User-defined research interests for filtering papers."""

    field: str = Field(..., description="Research field or topic of interest")
    keywords: Optional[list[str]] = Field(default=None, description="Optional keywords to focus on")
    max_papers: int = Field(default=10, description="Maximum number of papers to return")
