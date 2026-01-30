"""
Clarifying Agent - Generates clarifying questions for research queries.

When a query is too vague, this agent generates targeted questions
to gather the context needed for thorough research.
"""

import json
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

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

Respond with a JSON object:
{
    "questions": ["Question 1?", "Question 2?", "Question 3?"]
}
"""


def generate_clarification_questions(query: str) -> list[str]:
    """
    Generate clarifying questions for a research query.

    Args:
        query: The user's research query

    Returns:
        A list of 3 clarifying questions
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": CLARIFYING_PROMPT},
            {"role": "user", "content": f"Generate clarifying questions for: {query}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )

    result = json.loads(response.choices[0].message.content)
    return result.get("questions", [])
