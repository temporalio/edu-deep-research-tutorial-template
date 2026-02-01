"""
Research Manager - Orchestrates the deep research pipeline.

This module coordinates the multi-agent research process:
1. Triage: Determine if clarification is needed
2. Clarification: Generate and collect clarifying questions
3. Planning: Create a web search strategy
4. Searching: Execute searches in parallel
5. Writing: Synthesize results into a report

IMPORTANT: This implementation has NO durability guarantees.
If the process fails at any point, all progress is lost.
In the tutorial, you'll add Temporal to make this durable.
"""

import asyncio
from typing import Optional

from deep_research.models import (
    ReportData,
    ResearchState,
    WebSearchPlan,
)
from deep_research.agents import (
    check_needs_clarification,
    generate_clarification_questions,
    create_search_plan,
    perform_web_search,
    write_report,
)


class ResearchManager:
    """
    Manages the deep research pipeline.

    WARNING: This implementation is NOT durable. If the process crashes:
    - All progress is lost
    - Expensive LLM calls must be repeated
    - Users must start over from the beginning

    The tutorial will show you how to add Temporal for durability.
    """

    def __init__(self):
        # In-memory state storage (lost on restart!)
        self._sessions: dict[str, ResearchState] = {}

    def get_session(self, session_id: str) -> Optional[ResearchState]:
        """Get a research session by ID."""
        return self._sessions.get(session_id)

    def create_session(self, session_id: str, query: str) -> ResearchState:
        """Create a new research session."""
        state = ResearchState(original_query=query)
        self._sessions[session_id] = state
        return state

    async def start_research(self, session_id: str, query: str) -> ResearchState:
        """
        Start a new research session.

        This checks if clarification is needed and either:
        - Returns clarification questions for the user to answer
        - Proceeds directly to research if the query is specific enough
        """
        state = self.create_session(session_id, query)

        # Check if the query needs clarification
        needs_clarification = await check_needs_clarification(query)

        if needs_clarification:
            # Generate clarifying questions
            questions = await generate_clarification_questions(query)
            state.clarification_questions = questions
            state.status = "awaiting_clarification"
        else:
            # Query is specific enough, proceed with research
            state.status = "researching"
            report = await self._run_research_pipeline(query)
            state.report_data = report
            state.status = "completed"

        return state

    async def provide_clarification(
        self, session_id: str, answer: str
    ) -> ResearchState:
        """
        Provide an answer to the current clarification question.

        After all questions are answered, research begins automatically.
        """
        state = self._sessions[session_id]
        has_more = state.answer_question(answer)

        if not has_more:
            # All questions answered, proceed with research
            state.status = "researching"
            context = "\n".join(f"- {q}: {a}" for q, a in zip(state.clarification_questions, state.clarification_responses))
            enriched_query = f"{state.original_query}\n\nClarifications:\n{context}"
            report = await self._run_research_pipeline(enriched_query)
            state.report_data = report
            state.status = "completed"

        return state

    async def _run_research_pipeline(self, query: str) -> ReportData:
        """
        Run the full research pipeline.

        WARNING: If this fails partway through, all progress is lost!
        The tutorial will show how to make each step durable with Temporal.
        """
        # Step 1: Create search plan
        print(f"Planning searches for: {query[:50]}...")
        search_plan = await create_search_plan(query)
        print(f"Created plan with {len(search_plan.searches)} searches")

        # Step 2: Execute searches (concurrently)
        print("Executing web searches...")
        search_results = await self._execute_searches(search_plan)
        print(f"Completed {len(search_results)} searches")

        # Step 3: Write report
        print("Writing research report...")
        report = await write_report(query, search_results)
        print("Report complete!")

        return report

    async def _execute_searches(self, plan: WebSearchPlan) -> list[str]:
        """Execute all searches concurrently."""
        tasks = [perform_web_search(item.query, item.reason) for item in plan.searches]
        return await asyncio.gather(*tasks)


# Global instance (for simple FastAPI usage)
research_manager = ResearchManager()
