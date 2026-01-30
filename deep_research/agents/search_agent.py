"""
Search Agent - Performs web searches and summarizes results.

This agent executes web searches and produces concise summaries
that will be used by the writer agent to create the final report.

Note: This is a simulated search agent for the tutorial. In production,
you would integrate with a real web search API (e.g., Tavily, Serper, Bing).
"""

import json
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SEARCH_PROMPT = """You are a research assistant that simulates web search results.

Given a search query and reason, generate a realistic summary of what
web search results might contain. Create informative, factual-sounding
content that would be useful for research.

Your summary should:
- Be 1-2 paragraphs, under 250 words
- Capture main points and key facts
- Include specific details, numbers, or examples where appropriate
- Be written in a note-taking style (concise, not full sentences if needed)
- Focus on information relevant to the research topic

Note: This is a simulation for educational purposes. In production,
this would be replaced with actual web search API calls.
"""


def perform_web_search(query: str, reason: str) -> str:
    """
    Perform a web search and return a summary of results.

    Args:
        query: The search query
        reason: Why this search is being performed

    Returns:
        A summary of the search results
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SEARCH_PROMPT},
            {
                "role": "user",
                "content": f"Search query: {query}\nReason for search: {reason}\n\nProvide a summary of search results:",
            },
        ],
        temperature=0.7,
    )

    return response.choices[0].message.content
