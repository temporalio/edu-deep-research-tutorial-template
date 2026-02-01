"""
Writer Agent - Synthesizes search results into a comprehensive report.

This agent takes the original query and all search summaries, then
produces a well-structured research report in markdown format.
"""

from agents import Agent, Runner

from deep_research.models import ReportData

WRITER_PROMPT = """You are a senior researcher writing a comprehensive research report.

You will be provided with:
1. The original research query
2. Summarized search results from multiple sources

Your task is to synthesize this information into a well-structured report.

The report should include:
- A clear introduction with context
- Multiple sections covering different aspects
- Specific details, examples, and data points
- A conclusion with key takeaways
- Suggested follow-up questions for further research

Format the report in markdown with proper headings (##, ###).
Aim for 500-1000 words of substantive content.
"""


def new_writer_agent() -> Agent:
    """Create a new writer agent."""
    return Agent(
        name="Writer Agent",
        instructions=WRITER_PROMPT,
        model="gpt-4o",  # Use the more capable model for writing
        output_type=ReportData,
    )


async def write_report(query: str, search_results: list[str]) -> ReportData:
    """
    Write a research report from search results.

    Args:
        query: The original research query
        search_results: List of summarized search results

    Returns:
        A ReportData object with the report and metadata
    """
    combined_results = "\n\n---\n\n".join(search_results)
    prompt = f"Original query: {query}\n\nSearch results:\n{combined_results}"

    agent = new_writer_agent()
    result = await Runner.run(agent, prompt)
    return result.final_output_as(ReportData)
