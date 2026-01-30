"""
Writer Agent - Synthesizes search results into a comprehensive report.

This agent takes the original query and all search summaries, then
produces a well-structured research report in markdown format.
"""

import json
import os

from openai import OpenAI
from dotenv import load_dotenv

from deep_research.models import ReportData

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("WRITER_MODEL", "gpt-4o")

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

Respond with a JSON object:
{
    "short_summary": "2-3 sentence summary of key findings",
    "markdown_report": "The full markdown report...",
    "follow_up_questions": ["Question 1?", "Question 2?", "Question 3?"]
}
"""


def write_report(query: str, search_results: list[str]) -> ReportData:
    """
    Write a research report from search results.

    Args:
        query: The original research query
        search_results: List of summarized search results

    Returns:
        A ReportData object with the report and metadata
    """
    combined_results = "\n\n---\n\n".join(search_results)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": WRITER_PROMPT},
            {
                "role": "user",
                "content": f"Original query: {query}\n\nSearch results:\n{combined_results}",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )

    result = json.loads(response.choices[0].message.content)
    return ReportData(
        short_summary=result.get("short_summary", ""),
        markdown_report=result.get("markdown_report", ""),
        follow_up_questions=result.get("follow_up_questions", []),
    )
