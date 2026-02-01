"""
FastAPI Backend for Deep Research Agent.

Run with: uv run run_server.py
"""

import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

from deep_research.research_manager import research_manager

app = FastAPI(title="Deep Research Agent")


# Request Models
class StartResearchRequest(BaseModel):
    query: str


class AnswerRequest(BaseModel):
    answer: str


# Static File Serving
@app.get("/")
async def serve_index():
    """Serve the main chat interface."""
    index_path = Path(__file__).parent / "ui" / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text())
    raise HTTPException(status_code=404, detail="Index page not found")


@app.get("/success")
async def serve_success():
    """Serve the success/results page."""
    success_path = Path(__file__).parent / "ui" / "success.html"
    if success_path.exists():
        return HTMLResponse(content=success_path.read_text())
    raise HTTPException(status_code=404, detail="Success page not found")


static_path = Path(__file__).parent / "ui"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


# API Endpoints
@app.post("/api/start-research")
async def start_research(request: StartResearchRequest):
    """Start a new research session."""
    session_id = f"research-{uuid.uuid4().hex[:8]}"
    state = await research_manager.start_research(session_id, request.query.strip())
    return {
        "session_id": session_id,
        "status": state.status,
        "clarification_questions": state.clarification_questions,
    }


@app.get("/api/status/{session_id}")
async def get_status(session_id: str):
    """Get the current status of a research session."""
    state = research_manager.get_session(session_id)

    # Compute current question for the UI
    current_question = None
    current_question_index = 0
    if state.clarification_questions:
        current_question_index = len(state.clarification_responses)
        if current_question_index < len(state.clarification_questions):
            current_question = state.clarification_questions[current_question_index]

    return {
        "session_id": session_id,
        "status": state.status,
        "clarification_questions": state.clarification_questions,
        "clarification_responses": state.clarification_responses,
        "current_question": current_question,
        "current_question_index": current_question_index,
    }


@app.post("/api/answer/{session_id}/{question_index}")
async def submit_answer(session_id: str, question_index: int, request: AnswerRequest):
    """Submit an answer to a clarification question."""
    state = await research_manager.provide_clarification(session_id, request.answer.strip())
    return {"status": "accepted", "session_status": state.status}


@app.get("/api/result/{session_id}")
async def get_result(session_id: str):
    """Get the final research result."""
    state = research_manager.get_session(session_id)
    return {
        "session_id": session_id,
        "short_summary": state.report_data.short_summary,
        "markdown_report": state.report_data.markdown_report,
        "follow_up_questions": state.report_data.follow_up_questions,
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    print("Starting Deep Research Agent on http://localhost:8234")
    print("Open your browser to http://localhost:8234 to use the chat interface")
    print("\nWARNING: This version has NO durability. If the server crashes,")
    print("all research sessions are lost. Complete the tutorial to add Temporal!")

    uvicorn.run(app, host="0.0.0.0", port=8234)
