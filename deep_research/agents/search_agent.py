"""
Search Agent - Performs web searches and summarizes results.

This agent uses the built-in WebSearchTool to execute real web searches
and produces concise summaries for the research report.
"""

from agents import Agent, Runner, WebSearchTool

from deep_research.models import SearchResult

SEARCH_PROMPT = """You are a research assistant that searches the web and summarizes results.

Given a search query and the reason for the search, use the web search tool
to find relevant information, then produce a concise summary.

Your summary should:
- Be 1-2 paragraphs, under 250 words
- Capture the main points and key facts
- Include specific details, numbers, or examples where appropriate
- Be written in a note-taking style (concise, not full sentences if needed)
- Focus on information relevant to the research reason provided
"""


def new_search_agent() -> Agent:
    """Create a new search agent with web search capabilities."""
    return Agent(
        name="Search Agent",
        instructions=SEARCH_PROMPT,
        model="gpt-4o-mini",
        tools=[WebSearchTool()],
        output_type=SearchResult,
    )


async def perform_web_search(query: str, reason: str) -> str:
    """
    Perform a web search and return a summary of results.

    Args:
        query: The search query
        reason: Why this search is being performed

    Returns:
        A summary of the search results
    """
    agent = new_search_agent()
    prompt = f"Search for: {query}\nReason for search: {reason}\n\nSearch the web and provide a summary of the results."
    result = await Runner.run(agent, prompt)
    search_result = result.final_output_as(SearchResult)
    return search_result.summary
