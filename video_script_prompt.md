# ChatGPT Prompt: Generate Video Tutorial Script

You are writing a video tutorial script for a **15-25 minute** tutorial titled **"Making AI Agents Durable with Temporal"** (or similar). The tutorial shows how to take an existing OpenAI Agents SDK deep research agent and add Temporal for automatic durability, recovery, and human-in-the-loop interaction.

---

## Audience

- **Intermediate developers** who know Python and have used APIs, but are **new to both AI agent frameworks and Temporal**.
- They understand async/await but have not built multi-agent pipelines before.
- They have heard of Temporal or workflow engines but haven't used one.

---

## Format Requirements

1. **Video script format**: Write it as a presenter script with clear section headers, spoken narration, and `[SCREEN]` annotations for what should be shown on screen (code editor, terminal, browser, Temporal dashboard).
2. **Tone**: Conversational, technical but approachable. Avoid filler. Be direct. Make jokes.
3. **Length**: Target 15-25 minutes of spoken content (roughly 2,500-4,000 words of narration).
4. **Live demo segments**: Include at least two demo segments where the presenter runs the app, shows the web UI, and shows the Temporal dashboard. One demo should show a failure/recovery scenario.
5. **Code walkthroughs**: When showing code, call out specific lines and explain what they do. Don't just flash code on screen.

---

## Project Overview

This project is a **deep research agent** built with the OpenAI Agents SDK. It takes a user's research query, optionally asks clarifying questions, searches the web, and produces a comprehensive markdown report.

The agent pipeline has **5 specialized agents**:

1. **Triage Agent** - Decides if the query needs clarification or is specific enough to research directly
2. **Clarifying Agent** - Generates 3 targeted clarifying questions when the query is too vague
3. **Planner Agent** - Creates a strategic web search plan (5-10 searches)
4. **Search Agent** - Executes web searches using the built-in `WebSearchTool` and summarizes results
5. **Writer Agent** - Synthesizes all search results into a structured markdown report

The app has a **FastAPI backend** serving a web UI where users submit queries, answer clarifying questions, and receive research reports.

---

## The Non-Durable Version (The "Before")

The tutorial starts by showing the existing, non-durable version. This is the code that works but has no recovery guarantees.

### `deep_research/research_manager.py` (non-durable version)

```python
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
```

**Key problems to highlight in the script:**

- `self._sessions` is an in-memory dict — lost on restart
- If the process crashes during `_run_research_pipeline`, all LLM calls (which cost money) are wasted
- No way to recover a research session after a server restart
- The human-in-the-loop flow (clarifying questions) is tied to a single process lifetime

---

## The Data Models

These Pydantic models define type-safe communication between agents:

### `deep_research/models.py`

```python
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
```

---

## The Agent Definitions

Each agent is built with the OpenAI Agents SDK using the `Agent` class with structured Pydantic outputs.

### Triage Agent (`deep_research/agents/triage_agent.py`)

```python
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
    return Agent(
        name="Triage Agent",
        instructions=TRIAGE_PROMPT,
        model="gpt-4o-mini",
        output_type=TriageResult,
    )
```

### Clarifying Agent (`deep_research/agents/clarifying_agent.py`)

```python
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
    return Agent(
        name="Clarifying Agent",
        instructions=CLARIFYING_PROMPT,
        model="gpt-4o-mini",
        output_type=ClarificationQuestions,
    )
```

### Planner Agent (`deep_research/agents/planner_agent.py`)

```python
from agents import Agent, Runner
from deep_research.models import WebSearchPlan

PLANNER_PROMPT = """You are a research planning assistant.

Given a research query, create a strategic web search plan. Generate between
5 and 10 specific search queries that will help gather comprehensive information.

For each search, provide:
- query: The exact search term to use
- reason: Why this search is important for the research

Consider searching for:
- Direct information about the main topic
- Related context and background
- Different perspectives or viewpoints
- Recent news or developments
- Expert opinions or reviews
"""

def new_planner_agent() -> Agent:
    return Agent(
        name="Planner Agent",
        instructions=PLANNER_PROMPT,
        model="gpt-4o-mini",
        output_type=WebSearchPlan,
    )
```

### Search Agent (`deep_research/agents/search_agent.py`)

```python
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
    return Agent(
        name="Search Agent",
        instructions=SEARCH_PROMPT,
        model="gpt-4o-mini",
        tools=[WebSearchTool()],
        output_type=SearchResult,
    )
```

### Writer Agent (`deep_research/agents/writer_agent.py`)

```python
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
    return Agent(
        name="Writer Agent",
        instructions=WRITER_PROMPT,
        model="gpt-4o",  # More capable model for writing
        output_type=ReportData,
    )
```

**Key points to highlight about the agents:**

- Each agent has a focused role with clear instructions
- Structured Pydantic `output_type` ensures type-safe responses
- The Search Agent uses `WebSearchTool()` for real web searches
- The Writer Agent uses `gpt-4o` (the more capable model) while others use `gpt-4o-mini` (cheaper, faster)
- Agents are stateless — the orchestration logic lives in the research manager

---

## The Temporal Solution (The "After")

This is the main focus of the tutorial. Show how adding Temporal makes the entire pipeline durable with minimal code changes.

### `deep_research/workflows/research_manager.py` (durable version)

```python
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

from agents import Runner

from deep_research.agents.triage_agent import new_triage_agent
from deep_research.agents.clarifying_agent import new_clarifying_agent
from deep_research.agents.planner_agent import new_planner_agent
from deep_research.agents.search_agent import new_search_agent
from deep_research.agents.writer_agent import new_writer_agent
from deep_research.models import (
    ReportData,
    WebSearchPlan,
    TriageResult,
    ClarificationQuestions,
)

@dataclass
class ClarificationResult:
    """Result from initial clarification check."""
    needs_clarifications: bool
    questions: Optional[list[str]] = None
    report_data: Optional[ReportData] = None

class InteractiveResearchManager:
    """
    Orchestrates the multi-agent research pipeline.

    All LLM calls are automatically durable via the OpenAI Agents SDK
    Temporal integration - no manual Activity wrapping needed.
    """

    def __init__(self):
        self.triage_agent = new_triage_agent()
        self.clarifying_agent = new_clarifying_agent()
        self.planner_agent = new_planner_agent()
        self.search_agent = new_search_agent()
        self.writer_agent = new_writer_agent()

    async def _plan_searches(self, query: str) -> WebSearchPlan:
        """Use the planner agent to create a search strategy."""
        result = await Runner.run(
            self.planner_agent,
            f"Create a search plan for: {query}",
        )
        return result.final_output_as(WebSearchPlan)

    async def _perform_searches(self, search_plan: WebSearchPlan) -> list[str]:
        """Execute all searches concurrently."""
        async def search(item) -> str:
            prompt = f"Search for: {item.query}\nReason: {item.reason}"
            result = await Runner.run(
                self.search_agent,
                prompt,
            )
            return str(result.final_output)

        tasks = [search(item) for item in search_plan.searches]
        return await asyncio.gather(*tasks)

    async def _write_report(self, query: str, search_results: list[str]) -> ReportData:
        """Use the writer agent to synthesize results into a report."""
        prompt = f"Original query: {query}\nSearch results: {search_results}"
        result = await Runner.run(
            self.writer_agent,
            prompt,
        )
        return result.final_output_as(ReportData)

    async def _run_research_pipeline(self, query: str) -> ReportData:
        """Execute the full research pipeline: plan -> search -> write."""
        # Plan searches
        print(f"Planning searches for: {query[:50]}...")
        search_plan = await self._plan_searches(query)

        # Execute searches concurrently
        print(f"Executing {len(search_plan.searches)} searches...")
        search_results = await self._perform_searches(search_plan)

        # Write report
        print("Writing research report...")
        report = await self._write_report(query, search_results)

        return report

    async def run_with_clarifications_complete(
        self,
        original_query: str,
        questions: list[str],
        responses: list[str],
    ) -> ReportData:
        """Complete research using clarification responses."""
        context = "\n".join(f"- {q}: {a}" for q, a in zip(questions, responses))
        enriched_query = f"{original_query}\n\nClarifications:\n{context}"
        return await self._run_research_pipeline(enriched_query)

    async def run_with_clarifications_start(self, query: str) -> ClarificationResult:
        """
        Start research and determine if clarifications are needed.

        Returns whether clarifications are needed and either:
        - The clarification questions (if needed)
        - The completed report (if query was specific enough)
        """
        # Step 1: Check if clarifications are needed
        triage_result = await Runner.run(
            self.triage_agent,
            query,
        )
        needs_clarification = triage_result.final_output_as(TriageResult)

        if needs_clarification.needs_clarification:
            # Step 2a: Generate clarifying questions
            clarify_result = await Runner.run(
                self.clarifying_agent,
                f"Generate clarifying questions for: {query}",
            )
            questions = clarify_result.final_output_as(ClarificationQuestions)
            return ClarificationResult(
                needs_clarifications=True,
                questions=questions.questions,
            )
        else:
            # Step 2b: Query is specific enough, run research directly
            report = await self._run_research_pipeline(query)
            return ClarificationResult(
                needs_clarifications=False,
                report_data=report,
            )
```

**Key differences from the non-durable version to highlight:**

- Uses `Runner.run()` directly instead of the standalone helper functions — this is critical because the `OpenAIAgentsPlugin` intercepts `Runner.run()` calls and makes them durable
- The class is used inside a Temporal workflow, so all its state is automatically persisted
- No in-memory session dict — state lives in the workflow
- Concurrent searches via `asyncio.gather` still work

### `deep_research/workflows/research_workflow.py` (the Temporal Workflow)

```python
"""
Interactive Research Workflow - Manages state and human-in-the-loop.
"""

from dataclasses import dataclass, field

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from deep_research.workflows.research_manager import InteractiveResearchManager
    from deep_research.models import ReportData


@dataclass
class UserQueryInput:
    """Input for starting research."""
    query: str


@dataclass
class SingleClarificationInput:
    """Input for providing a single clarification answer."""
    answer: str


@dataclass
class ResearchStatus:
    """Current status of the research workflow."""
    original_query: str | None
    clarification_questions: list[str]
    clarification_responses: list[str]
    status: str


@dataclass
class InteractiveResearchResult:
    """Final result from the research workflow."""
    short_summary: str
    markdown_report: str
    follow_up_questions: list[str]


@workflow.defn
class InteractiveResearchWorkflow:
    """Workflow for interactive research with clarifying questions."""

    def __init__(self) -> None:
        self.research_manager = InteractiveResearchManager()
        self.original_query: str | None = None
        self.clarification_questions: list[str] = []
        self.clarification_responses: list[str] = []
        self.report_data: ReportData | None = None
        self.research_initialized: bool = False

    def _build_result(
        self,
        summary: str,
        report: str,
        questions: list[str],
    ) -> InteractiveResearchResult:
        return InteractiveResearchResult(
            short_summary=summary,
            markdown_report=report,
            follow_up_questions=questions,
        )

    @workflow.run
    async def run(self) -> InteractiveResearchResult:
        """Main workflow loop - waits for research to start and complete."""
        await workflow.wait_condition(lambda: self.research_initialized)

        if self.clarification_questions:
            await workflow.wait_condition(
                lambda: len(self.clarification_responses) >= len(self.clarification_questions)
            )
            self.report_data = await self.research_manager.run_with_clarifications_complete(
                self.original_query,
                self.clarification_questions,
                self.clarification_responses,
            )

        return self._build_result(
            self.report_data.short_summary,
            self.report_data.markdown_report,
            self.report_data.follow_up_questions,
        )

    @workflow.query
    def get_status(self) -> ResearchStatus:
        """Get current research status."""
        if self.report_data:
            status = "completed"
        elif self.clarification_questions and len(self.clarification_responses) < len(self.clarification_questions):
            status = "awaiting_clarification"
        elif self.original_query:
            status = "researching"
        else:
            status = "pending"

        return ResearchStatus(
            original_query=self.original_query,
            clarification_questions=self.clarification_questions,
            clarification_responses=self.clarification_responses,
            status=status,
        )

    @workflow.update
    async def start_research(self, input: UserQueryInput) -> ResearchStatus:
        """Start a new research session."""
        self.original_query = input.query
        result = await self.research_manager.run_with_clarifications_start(self.original_query)

        if result.needs_clarifications:
            self.clarification_questions = result.questions
        else:
            self.report_data = result.report_data

        self.research_initialized = True
        return self.get_status()

    @workflow.update
    async def provide_clarification(self, input: SingleClarificationInput) -> ResearchStatus:
        """Provide an answer to the current clarification question."""
        self.clarification_responses.append(input.answer)
        return self.get_status()
```

**Key Temporal concepts to explain in the script:**

- `@workflow.defn` and `@workflow.run` — marks this as a Temporal workflow
- `workflow.wait_condition()` — pauses the workflow until a condition is true (durable waiting, costs nothing)
- `@workflow.query` — lets external code read workflow state without affecting execution
- `@workflow.update` — lets external code send data into the workflow AND wait for a response (used for human-in-the-loop)
- `workflow.unsafe.imports_passed_through()` — needed to import non-workflow-safe code that runs inside activities
- The workflow holds state as instance variables — Temporal persists this automatically

### `run_worker.py` (Temporal Worker)

```python
"""
Temporal Worker for the Deep Research Agent.

The OpenAIAgentsPlugin makes all Runner.run() calls automatically durable.
"""

import asyncio
from datetime import timedelta

from dotenv import load_dotenv
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.worker import Worker
from temporalio.contrib.openai_agents import OpenAIAgentsPlugin, ModelActivityParameters

from deep_research.workflows.research_workflow import InteractiveResearchWorkflow

load_dotenv()  # Load OPENAI_API_KEY from .env

TASK_QUEUE = "deep-research-queue"


async def main():
    """Start the Worker with OpenAI Agents integration."""

    # Configure OpenAI Agents plugin for automatic LLM durability
    openai_plugin = OpenAIAgentsPlugin(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=120),
            retry_policy=RetryPolicy(
                initial_interval=timedelta(seconds=1),
                maximum_interval=timedelta(seconds=30),
                backoff_coefficient=2.0,
                maximum_attempts=5,
            ),
        )
    )

    # Connect to Temporal
    client = await Client.connect(
        "localhost:7233",
        namespace="default",
        plugins=[openai_plugin],
    )

    # Create worker
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[InteractiveResearchWorkflow],
    )

    print("Worker started on task queue: deep-research-queue")
    print("Press Ctrl+C to stop")

    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
```

**Key points to explain:**

- `OpenAIAgentsPlugin` — this is the magic. It intercepts every `Runner.run()` call inside workflows and automatically wraps them as Temporal Activities
- `ModelActivityParameters` — configures timeout and retry behavior for LLM calls
- `RetryPolicy` — automatic exponential backoff retries (handles transient OpenAI API failures)
- The worker registers the workflow class and listens on a task queue
- No manual Activity definitions needed — the plugin handles everything

### `run_server.py` (FastAPI Server with Temporal)

```python
"""
FastAPI Backend with Temporal Integration.
"""

import uuid
from datetime import timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from temporalio.client import Client
from temporalio.contrib.openai_agents import OpenAIAgentsPlugin, ModelActivityParameters

from deep_research.workflows.research_workflow import (
    InteractiveResearchWorkflow,
    UserQueryInput,
    SingleClarificationInput,
)

TASK_QUEUE = "deep-research-queue"

app = FastAPI(title="Deep Research Agent")

temporal_client: Client = None


@app.on_event("startup")
async def startup():
    """Connect to Temporal on server startup."""
    global temporal_client

    openai_plugin = OpenAIAgentsPlugin(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=120),
        )
    )

    temporal_client = await Client.connect(
        "localhost:7233",
        namespace="default",
        plugins=[openai_plugin],
    )
    print("Connected to Temporal!")


class StartResearchRequest(BaseModel):
    query: str


class AnswerRequest(BaseModel):
    answer: str


@app.post("/api/start-research")
async def start_research(request: StartResearchRequest):
    """Start a new research workflow."""
    workflow_id = f"research-{uuid.uuid4()}"

    handle = await temporal_client.start_workflow(
        InteractiveResearchWorkflow.run,
        id=workflow_id,
        task_queue=TASK_QUEUE,
    )

    status = await handle.execute_update(
        InteractiveResearchWorkflow.start_research,
        UserQueryInput(query=request.query.strip()),
    )

    return {
        "session_id": workflow_id,
        "status": status.status,
        "clarification_questions": status.clarification_questions,
    }


@app.get("/api/status/{session_id}")
async def get_status(session_id: str):
    """Query the workflow status."""
    handle = temporal_client.get_workflow_handle(session_id)
    status = await handle.query(InteractiveResearchWorkflow.get_status)

    # Compute current question for the UI
    current_question = None
    current_question_index = 0
    if status.clarification_questions:
        current_question_index = len(status.clarification_responses)
        if current_question_index < len(status.clarification_questions):
            current_question = status.clarification_questions[current_question_index]

    return {
        "session_id": session_id,
        "status": status.status,
        "clarification_questions": status.clarification_questions,
        "clarification_responses": status.clarification_responses,
        "current_question": current_question,
        "current_question_index": current_question_index,
    }


@app.post("/api/answer/{session_id}/{question_index}")
async def submit_answer(session_id: str, question_index: int, request: AnswerRequest):
    """Send a clarification answer via workflow update."""
    handle = temporal_client.get_workflow_handle(session_id)

    status = await handle.execute_update(
        InteractiveResearchWorkflow.provide_clarification,
        SingleClarificationInput(answer=request.answer.strip()),
    )
    return {"status": "accepted", "session_status": status.status}


@app.get("/api/result/{session_id}")
async def get_result(session_id: str):
    """Get the final workflow result."""
    handle = temporal_client.get_workflow_handle(session_id)
    result = await handle.result()
    return {
        "session_id": session_id,
        "short_summary": result["short_summary"],
        "markdown_report": result["markdown_report"],
        "follow_up_questions": result["follow_up_questions"],
    }
```

**Key points to explain in the server code:**

- `start_workflow()` — starts a new workflow instance (returns immediately)
- `execute_update()` — sends data into the workflow and waits for the update handler to return (used for `start_research` and `provide_clarification`)
- `handle.query()` — reads workflow state without affecting execution (used for status polling)
- `handle.result()` — waits for the workflow to complete and returns the final result
- The server is now stateless — all state lives in Temporal. You can restart the server and existing research sessions continue.
- The `workflow_id` is the session ID — this is how the server reconnects to existing workflows

---

## Script Structure Guidance

Structure the script in this order:

### 1. Hook / Intro (1-2 minutes)

- Open with the problem: "Your AI agent just spent $5 on API calls researching for 10 minutes... then your server crashed. Everything's gone."
- Show a quick preview of the finished product (the research agent working with Temporal dashboard visible)
- State what viewers will learn

### 2. The Existing App (3-4 minutes)

- `[SCREEN: code editor]` Walk through the non-durable `ResearchManager` — show the in-memory dict, the pipeline steps
- `[SCREEN: browser]` Quick demo of the working app — submit a query, see clarifying questions, get a report
- `[SCREEN: terminal]` Show what happens when you kill the process mid-research: everything is lost

### 3. What is Temporal? (2-3 minutes)

- Brief conceptual explanation: durable execution, workflows survive process crashes
- Key concepts: Workflows (the durable function), Activities (the side effects), Workers (the execution), Queries (read state), Updates (send data in)
- Do NOT spend too long here — just enough for viewers to follow along

### 4. Adding Temporal — The Workflow (5-7 minutes)

- `[SCREEN: code editor]` Walk through `research_workflow.py` line by line
- Explain `@workflow.defn`, `@workflow.run`, `wait_condition`, `@workflow.query`, `@workflow.update`
- Show the human-in-the-loop pattern: start_research update -> wait for clarifications -> provide_clarification update -> wait_condition triggers research
- `[SCREEN: code editor]` Walk through the durable `InteractiveResearchManager` — highlight that `Runner.run()` calls are now automatically wrapped as Activities

### 5. The Worker and Plugin (2-3 minutes)

- `[SCREEN: code editor]` Walk through `run_worker.py`
- Explain `OpenAIAgentsPlugin` — this is the key integration point
- Explain retry policies and why they matter for LLM calls

### 6. The Server Changes (2-3 minutes)

- `[SCREEN: code editor]` Walk through the updated `run_server.py`
- Show how API endpoints now use `start_workflow`, `execute_update`, `query`
- Highlight that the server is now stateless

### 7. Live Demo (3-5 minutes)

- `[SCREEN: terminal + browser + Temporal dashboard]` Start the worker and server
- Submit a research query through the web UI
- `[SCREEN: Temporal dashboard]` Show the workflow running — the event history, the activity executions
- Answer clarifying questions, watch the workflow progress
- **Kill the worker mid-research, restart it** — show that the workflow picks up where it left off
- Show the completed report

### 8. Recap & What's Next (1-2 minutes)

- Summarize what was added: workflow, plugin, queries/updates for human-in-the-loop
- Emphasize the key takeaway: "You didn't have to rewrite your agent logic. The plugin made existing `Runner.run()` calls durable automatically."
- Point to further resources: Temporal docs, the sample repo

---

## Important Notes for Generating the Script

- Use the **exact code** provided above in the walkthroughs. Do not invent or modify the code.
- When referencing code, cite specific class names, method names, and line-level details.
- The `OpenAIAgentsPlugin` from `temporalio.contrib.openai_agents` is the central integration — emphasize that it makes `Runner.run()` calls automatically durable without manual Activity wrapping.
- `workflow.wait_condition()` is the mechanism for durable human-in-the-loop waiting — it costs nothing and survives restarts.
- The script should feel like a natural tutorial narration, not a documentation reading. Use phrases like "Let's look at...", "Notice how...", "The key thing here is..."
- Include transitions between sections so it flows as a continuous video.
- Add `[SCREEN: ...]` annotations for every visual change (switching between code editor, terminal, browser, Temporal dashboard).

Now generate the full video script.
