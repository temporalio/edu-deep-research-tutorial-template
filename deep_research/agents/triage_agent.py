"""
Triage Agent - Determines if a research query needs clarification.

This agent analyzes user queries to decide whether they are specific enough
to proceed with research, or if clarifying questions should be asked first.
"""

from agents import Agent, Runner

from deep_research.models import TriageResult

TRIAGE_PROMPT = """You are a triage agent that determines if a research query needs clarifying questions.

Analyze the user's query and decide if it needs clarification.

A query NEEDS CLARIFICATION if it:
- Lacks specific details about preferences (budget, timing, style, etc.)
- Is too broad (like "best restaurants" without location/cuisine preferences)
- Would benefit from understanding user's specific needs or constraints
- Contains vague terms like "best", "good", "nice" without criteria

A query is SPECIFIC ENOUGH if it:
- Has clear, detailed parameters and constraints
- Is a factual lookup that doesn't need user preferences
- Has sufficient context to conduct focused research

Provide your decision with a brief explanation.
"""


def new_triage_agent() -> Agent:
    """Create a new triage agent."""
    return Agent(
        name="Triage Agent",
        instructions=TRIAGE_PROMPT,
        model="gpt-4o-mini",
        output_type=TriageResult,
    )


async def check_needs_clarification(query: str) -> bool:
    """
    Check if a research query needs clarifying questions.

    Args:
        query: The user's research query

    Returns:
        True if the query needs clarification, False if it's specific enough
    """
    agent = new_triage_agent()
    result = await Runner.run(agent, query)
    triage_result = result.final_output_as(TriageResult)
    return triage_result.needs_clarification
