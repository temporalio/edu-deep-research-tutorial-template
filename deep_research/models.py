"""
Data models for the Deep Research Agent.

These models define the structure of data flowing through the research pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class WebSearchItem:
    """A single web search to perform."""
    query: str
    reason: str


@dataclass
class WebSearchPlan:
    """A plan containing multiple web searches."""
    searches: list[WebSearchItem]


@dataclass
class ReportData:
    """The final research report data."""
    short_summary: str
    markdown_report: str
    follow_up_questions: list[str]


@dataclass
class ClarificationResult:
    """Result from checking if clarifications are needed."""
    needs_clarification: bool
    questions: list[str] = field(default_factory=list)
    report_data: Optional[ReportData] = None


@dataclass
class ResearchState:
    """
    Tracks the current state of a research session.

    This state is used to coordinate the multi-step research process
    and handle human-in-the-loop interactions.
    """
    original_query: str
    status: str = "pending"  # pending, awaiting_clarification, researching, completed
    clarification_questions: list[str] = field(default_factory=list)
    clarification_responses: dict[str, str] = field(default_factory=dict)
    current_question_index: int = 0
    report_data: Optional[ReportData] = None

    def get_current_question(self) -> Optional[str]:
        """Get the current clarification question that needs an answer."""
        if self.current_question_index >= len(self.clarification_questions):
            return None
        return self.clarification_questions[self.current_question_index]

    def has_more_questions(self) -> bool:
        """Check if there are more questions to answer."""
        return self.current_question_index < len(self.clarification_questions)

    def answer_current_question(self, answer: str) -> bool:
        """
        Record an answer to the current question and advance.
        Returns True if more questions remain.
        """
        question_key = f"question_{self.current_question_index}"
        self.clarification_responses[question_key] = answer
        self.current_question_index += 1
        return self.has_more_questions()


@dataclass
class PDFGenerationResult:
    """Result from PDF generation."""
    pdf_file_path: str
    success: bool
    error_message: Optional[str] = None
