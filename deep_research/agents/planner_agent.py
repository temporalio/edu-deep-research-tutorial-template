"""
Planner Agent - Creates a web search plan for research queries.

This agent takes a research query (potentially enriched with clarification
responses) and generates a strategic plan of web searches to conduct.
"""

from agents import Agent, Runner

from deep_research.models import WebSearchPlan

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
"""


def new_planner_agent() -> Agent:
    """Create a new planner agent."""
    return Agent(
        name="Planner Agent",
        instructions=PLANNER_PROMPT,
        model="gpt-4o-mini",
        output_type=WebSearchPlan,
    )


async def create_search_plan(query: str) -> WebSearchPlan:
    """
    Create a web search plan for a research query.

    Args:
        query: The research query (may include clarification context)

    Returns:
        A WebSearchPlan containing the searches to perform
    """
    agent = new_planner_agent()
    result = await Runner.run(agent, f"Create a search plan for: {query}")
    return result.final_output_as(WebSearchPlan)
