#!/usr/bin/env python3
"""
Main entry point for the astrophysics paper summarizer.
"""

import argparse
from dotenv import load_dotenv
from src.config import load_config
from src.astroph.models import UserQuery
from src.astroph.pipeline import PaperPipeline


def main():
    """Run the paper summarization pipeline."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Fetch, filter, and summarize recent astrophysics papers from arXiv"
    )
    parser.add_argument(
        "--field",
        type=str,
        required=True,
        help="Research field or topic of interest",
    )
    parser.add_argument(
        "--keywords",
        type=str,
        nargs="+",
        help="Optional keywords to focus on",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=10,
        help="Maximum number of papers to return (default: 10)",
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="Disable RAG filtering (process all papers with LLM)",
    )
    parser.add_argument(
        "--no-slack",
        action="store_true",
        help="Don't post results to Slack",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        help="Path to save results as JSON",
    )
    parser.add_argument(
        "--save-index",
        type=str,
        nargs=2,
        metavar=("INDEX_PATH", "PAPERS_PATH"),
        help="Save RAG index and papers to specified paths",
    )
    parser.add_argument(
        "--load-index",
        type=str,
        nargs=2,
        metavar=("INDEX_PATH", "PAPERS_PATH"),
        help="Load RAG index and papers from specified paths (skip scraping)",
    )

    args = parser.parse_args()

    config = load_config()

    user_query = UserQuery(
        field=args.field,
        keywords=args.keywords,
        max_papers=args.max_papers,
    )

    pipeline = PaperPipeline(
        embedding_provider=config.embedding_provider,
        embedding_model=config.embedding_model,
        llm_provider=config.llm_provider,
        llm_model=config.llm_model,
        slack_token=config.slack_token,
        slack_channel=config.slack_channel,
        ollama_base_url=config.ollama_base_url,
    )

    if args.load_index:
        print(f"Loading saved index from {args.load_index[0]}...")
        pipeline.load_rag_index(args.load_index[0], args.load_index[1])

    results = pipeline.run(
        user_query=user_query,
        use_rag=not args.no_rag,
        post_to_slack=not args.no_slack,
        save_to_json=args.save_json,
    )

    if args.save_index:
        pipeline.save_rag_index(args.save_index[0], args.save_index[1])

    print(f"\n{'='*60}")
    print(f"Found {len(results)} relevant papers")
    print(f"{'='*60}\n")

    for i, paper in enumerate(results, 1):
        print(f"{i}. {paper.title}")
        print(f"   {paper.summary}")
        print(f"   {paper.paper_url}\n")


if __name__ == "__main__":
    main()
