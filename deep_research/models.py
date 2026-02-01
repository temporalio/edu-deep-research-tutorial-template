"""
Data models for the Deep Research Agent.

These models define the structure of data flowing through the research pipeline.
Uses Pydantic for compatibility with the OpenAI Agents SDK.
"""

from typing import Optional
from pydantic import BaseModel, Field


class WebSearchItem(BaseModel):
    """A single web search to perform."""
    query: str = Field(description="The search query to execute")
    reason: str = Field(description="Why this search is important for the research")


class WebSearchPlan(BaseModel):
    """A plan containing multiple web searches."""
    searches: list[WebSearchItem] = Field(description="List of searches to perform")


class ReportData(BaseModel):
    """The final research report data."""
    short_summary: str = Field(description="2-3 sentence summary of key findings")
    markdown_report: str = Field(description="Full markdown-formatted research report")
    follow_up_questions: list[str] = Field(description="Suggested questions for further research")


class TriageResult(BaseModel):
    """Result from the triage agent."""
    needs_clarification: bool = Field(description="Whether the query needs clarifying questions")
    reason: str = Field(description="Explanation for the decision")


class ClarificationQuestions(BaseModel):
    """Clarifying questions generated for a vague query."""
    questions: list[str] = Field(description="List of clarifying questions to ask")


class SearchResult(BaseModel):
    """Summary of web search results."""
    summary: str = Field(description="Concise summary of the search results")


# State tracking for research sessions (used by ResearchManager)
class ResearchState(BaseModel):
    """
    Tracks the current state of a research session.

    This state is used to coordinate the multi-step research process
    and handle human-in-the-loop interactions.
    """
    original_query: str
    status: str = "pending"  # pending, awaiting_clarification, researching, completed
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_responses: list[str] = Field(default_factory=list)
    report_data: Optional[ReportData] = None

    def answer_question(self, answer: str) -> bool:
        """
        Record an answer to the current question and advance.
        Returns True if more questions remain.
        """
        self.clarification_responses.append(answer)
        return len(self.clarification_responses) < len(self.clarification_questions)
