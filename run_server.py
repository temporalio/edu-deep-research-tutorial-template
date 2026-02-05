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


@app.get("/")
async def serve_index():
    index_path = Path(__file__).parent / "ui" / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text())
    raise HTTPException(status_code=404, detail="Index page not found")


@app.get("/success")
async def serve_success():
    success_path = Path(__file__).parent / "ui" / "success.html"
    if success_path.exists():
        return HTMLResponse(content=success_path.read_text())
    raise HTTPException(status_code=404, detail="Success page not found")


static_path = Path(__file__).parent / "ui"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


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


@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    print("Starting Deep Research Agent on http://localhost:8234")
    print("Make sure your Temporal Worker is running: uv run run_worker.py")
    uvicorn.run(app, host="0.0.0.0", port=8234)