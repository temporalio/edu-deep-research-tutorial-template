"""
Planner Agent - Creates a web search plan for research queries.

This agent takes a research query (potentially enriched with clarification
responses) and generates a strategic plan of web searches to conduct.
"""

import json
import os

from openai import OpenAI
from dotenv import load_dotenv

from deep_research.models import WebSearchItem, WebSearchPlan

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

PLANNER_PROMPT = """You are a research planning assistant.

Given a research query, create a strategic web search plan. Generate between
5 and 10 specific search queries that will help gather comprehensive information.

For each search, provide:
- query: The exact search term to use
- reason: Why this search is important for the research

Consider searching for:
- Direct information about the main topic
- Related context and background
- Different perspectives or viewpoints
- Recent news or developments
- Expert opinions or reviews

Respond with a JSON object:
{
    "searches": [
        {"query": "search term 1", "reason": "why this search matters"},
        {"query": "search term 2", "reason": "why this search matters"}
    ]
}
"""


def create_search_plan(query: str) -> WebSearchPlan:
    """
    Create a web search plan for a research query.

    Args:
        query: The research query (may include clarification context)

    Returns:
        A WebSearchPlan containing the searches to perform
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": f"Create a search plan for: {query}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.5,
    )

    result = json.loads(response.choices[0].message.content)
    searches = [
        WebSearchItem(query=s["query"], reason=s["reason"])
        for s in result.get("searches", [])
    ]
    return WebSearchPlan(searches=searches)
