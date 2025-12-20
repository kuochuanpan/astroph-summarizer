"""
LLM-based paper filtering service using pydantic_ai.
"""

from typing import Literal
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from .models import Paper, FilteredPaper, UserQuery


class LLMFilter:
    """Filters and summarizes papers using LLM with structured output."""

    def __init__(
        self,
        llm_provider: Literal["openai", "ollama"] = "openai",
        model_name: str = "gpt-4o-mini",
        ollama_base_url: str = "http://localhost:11434/v1",
    ):
        """
        Initialize the LLM filter.

        Args:
            llm_provider: Which LLM service to use ("openai" or "ollama").
            model_name: Name of the model to use.
            ollama_base_url: Base URL for Ollama API (with /v1 suffix).
        """
        self.llm_provider = llm_provider
        self.model_name = model_name

        # Configure the model based on provider
        if llm_provider == "openai":
            model_str = f"openai:{model_name}"
            model = model_str
        elif llm_provider == "ollama":
            # For Ollama, use OpenAIChatModel with OllamaProvider
            ollama_provider = OllamaProvider(base_url=ollama_base_url)
            model = OpenAIChatModel(
                model_name=model_name,
                provider=ollama_provider,
            )
        else:
            raise ValueError(f"Unknown LLM provider: {llm_provider}")

        self.agent = Agent(
            model=model,
            output_type=list[FilteredPaper],
            system_prompt=(
                "You are an expert astrophysics researcher. Your task is to analyze "
                "academic papers and determine their relevance to a specific research field. "
                "For relevant papers, provide a concise 1-3 sentence summary highlighting "
                "the key findings and methodology. Only include papers that are directly "
                "relevant to the user's specified research interests."
            ),
        )

    def filter_papers(self, papers: list[Paper], user_query: UserQuery) -> list[FilteredPaper]:
        """
        Filter papers based on user query and generate summaries.

        Args:
            papers: List of papers to filter.
            user_query: User's research interests and filtering criteria.

        Returns:
            List of FilteredPaper objects with summaries.
        """
        papers_text = self._format_papers_for_llm(papers)

        prompt = self._build_prompt(user_query, papers_text)

        result = self.agent.run_sync(prompt)

        filtered_papers = result.output

        if user_query.max_papers and len(filtered_papers) > user_query.max_papers:
            filtered_papers = filtered_papers[: user_query.max_papers]

        return filtered_papers

    def _format_papers_for_llm(self, papers: list[Paper]) -> str:
        """Format papers into a readable string for the LLM."""
        formatted = []
        for i, paper in enumerate(papers, 1):
            formatted.append(
                f"Paper {i}:\n"
                f"Title: {paper.title}\n"
                f"URL: {paper.paper_url}\n"
                f"Abstract: {paper.abstract}\n"
            )
        return "\n---\n".join(formatted)

    def _build_prompt(self, user_query: UserQuery, papers_text: str) -> str:
        """Build the prompt for the LLM."""
        keywords_text = ""
        if user_query.keywords:
            keywords_text = f"\nKeywords to focus on: {', '.join(user_query.keywords)}"

        prompt = f"""
Research Field: {user_query.field}{keywords_text}

Please analyze the following papers and return ONLY those that are directly relevant
to the research field specified above. For each relevant paper, provide:
1. The exact title as given
2. A concise 1-3 sentence summary of the paper's key contributions
3. The paper URL

Papers to analyze:

{papers_text}

Return your results as a structured list of relevant papers with summaries.
"""
        return prompt
