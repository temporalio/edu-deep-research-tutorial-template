"""
Triage Agent - Determines if a research query needs clarification.

This agent analyzes user queries to decide whether they are specific enough
to proceed with research, or if clarifying questions should be asked first.
"""

import json
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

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

Respond with a JSON object:
{
    "needs_clarification": true/false,
    "reason": "Brief explanation of your decision"
}
"""


def check_needs_clarification(query: str) -> bool:
    """
    Check if a research query needs clarifying questions.

    Args:
        query: The user's research query

    Returns:
        True if the query needs clarification, False if it's specific enough
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": TRIAGE_PROMPT},
            {"role": "user", "content": query},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    result = json.loads(response.choices[0].message.content)
    return result.get("needs_clarification", True)
