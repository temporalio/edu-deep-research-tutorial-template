"""
Clarifying Agent - Generates clarifying questions for research queries.

When a query is too vague, this agent generates targeted questions
to gather the context needed for thorough research.
"""

from agents import Agent, Runner

from deep_research.models import ClarificationQuestions

CLARIFYING_PROMPT = """You are a research assistant that generates clarifying questions.

Given a research query, generate 3 concise clarifying questions to gather
more context. These questions should help you understand:
- The user's specific preferences or constraints
- The scope and focus of their research
- Any particular aspects they want emphasized

Guidelines:
1. Ask exactly 3 questions
2. Be concise - each question should be one sentence
3. Make questions specific to the query topic
4. Avoid asking for information already provided
5. Use a friendly, non-condescending tone
"""


def new_clarifying_agent() -> Agent:
    """Create a new clarifying agent."""
    return Agent(
        name="Clarifying Agent",
        instructions=CLARIFYING_PROMPT,
        model="gpt-4o-mini",
        output_type=ClarificationQuestions,
    )


async def generate_clarification_questions(query: str) -> list[str]:
    """
    Generate clarifying questions for a research query.

    Args:
        query: The user's research query

    Returns:
        A list of 3 clarifying questions
    """
    agent = new_clarifying_agent()
    result = await Runner.run(agent, f"Generate clarifying questions for: {query}")
    questions = result.final_output_as(ClarificationQuestions)
    return questions.questions
