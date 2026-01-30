"""
FastAPI Backend for Deep Research Agent.

This server provides:
- A web UI for interacting with the research agent
- REST API endpoints for the research workflow
- WebSocket support for real-time updates (optional)

Run with: uv run run_server.py
"""

import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

from deep_research.research_manager import research_manager
from deep_research.pdf_generator import generate_pdf

# Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8234"))

# FastAPI app
app = FastAPI(
    title="Deep Research Agent",
    description="An AI-powered research assistant with human-in-the-loop capabilities",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Request/Response Models
# ============================================

class StartResearchRequest(BaseModel):
    query: str


class AnswerRequest(BaseModel):
    answer: str


class StatusResponse(BaseModel):
    session_id: str
    status: str
    original_query: Optional[str] = None
    current_question: Optional[str] = None
    current_question_index: int = 0
    total_questions: int = 0


class ResultResponse(BaseModel):
    session_id: str
    short_summary: str
    markdown_report: str
    follow_up_questions: list[str]


# ============================================
# Static File Serving
# ============================================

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


# Mount static files
static_path = Path(__file__).parent / "ui"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


# ============================================
# API Endpoints
# ============================================

@app.post("/api/start-research")
async def start_research(request: StartResearchRequest):
    """
    Start a new research session.

    This will either:
    - Return clarification questions if the query needs more context
    - Start research immediately if the query is specific enough
    """
    session_id = f"research-{uuid.uuid4().hex[:8]}"

    try:
        state = await research_manager.start_research(session_id, request.query.strip())

        return {
            "session_id": session_id,
            "status": state.status,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status/{session_id}")
async def get_status(session_id: str):
    """Get the current status of a research session."""
    state = research_manager.get_session(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    return StatusResponse(
        session_id=session_id,
        status=state.status,
        original_query=state.original_query,
        current_question=state.get_current_question(),
        current_question_index=state.current_question_index,
        total_questions=len(state.clarification_questions),
    )


@app.post("/api/answer/{session_id}/{question_index}")
async def submit_answer(session_id: str, question_index: int, request: AnswerRequest):
    """Submit an answer to a clarification question."""
    state = research_manager.get_session(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    if state.status != "awaiting_clarification":
        raise HTTPException(status_code=400, detail="Session is not awaiting clarification")

    try:
        state = await research_manager.provide_clarification(session_id, request.answer.strip())

        return {
            "status": "accepted",
            "session_status": state.status,
            "questions_remaining": len(state.clarification_questions) - state.current_question_index,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/result/{session_id}")
async def get_result(session_id: str):
    """Get the final research result."""
    state = research_manager.get_session(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    if state.status != "completed":
        raise HTTPException(status_code=400, detail="Research not complete yet")

    if not state.report_data:
        raise HTTPException(status_code=500, detail="Report data missing")

    return ResultResponse(
        session_id=session_id,
        short_summary=state.report_data.short_summary,
        markdown_report=state.report_data.markdown_report,
        follow_up_questions=state.report_data.follow_up_questions,
    )


@app.post("/api/generate-pdf/{session_id}")
async def generate_pdf_endpoint(session_id: str):
    """Generate a PDF from the research report."""
    state = research_manager.get_session(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    if not state.report_data:
        raise HTTPException(status_code=400, detail="No report available")

    result = generate_pdf(state.report_data.markdown_report)

    if not result.success:
        raise HTTPException(status_code=500, detail=result.error_message)

    return {
        "success": True,
        "pdf_path": result.pdf_file_path,
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "mode": "non-temporal",  # Will change to "temporal" after tutorial
    }


# ============================================
# Main Entry Point
# ============================================

if __name__ == "__main__":
    import uvicorn

    print(f"Starting Deep Research Agent on http://{API_HOST}:{API_PORT}")
    print("Open your browser to http://localhost:8234 to use the chat interface")
    print("\nWARNING: This version has NO durability. If the server crashes,")
    print("all research sessions are lost. Complete the tutorial to add Temporal!")

    uvicorn.run("run_server:app", host=API_HOST, port=API_PORT, reload=True)
