from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .agent_graph import SYSTEM_PROMPT, prepare_graph, validate_graph
except ImportError:
    from agent_graph import SYSTEM_PROMPT, prepare_graph, validate_graph

app = FastAPI(title="Chess AI LangGraph Backend (SFT V3)", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PrepareRequest(BaseModel):
    fen: str
    retry_count: int = 0
    error_feedback: str | None = None


class ValidateRequest(BaseModel):
    fen: str
    raw_model_output: str
    retry_count: int = 0


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/agent/prepare")
def prepare_turn(req: PrepareRequest):
    try:
        result = prepare_graph.invoke(
            {
                "fen": req.fen,
                "retry_count": req.retry_count,
                "error_feedback": req.error_feedback,
                "raw_model_output": None,
                "ascii_board": "",
                "phase": "",
                "material": "0",
                "threats": [],
                "legal_moves_uci": [],
                "safe_moves": [],
                "risky_moves": [],
                "formatted_prompt": "",
                "selected_move": None,
                "validation_status": "",
                "new_fen": None,
                "step_logs": [],
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    return {
        "system_prompt": SYSTEM_PROMPT,
        "formatted_prompt": result["formatted_prompt"],
        "ascii_board": result["ascii_board"],
        "phase": result["phase"],
        "material": result["material"],
        "threats": result["threats"],
        "legal_moves_uci": result["legal_moves_uci"],
        "safe_moves": result["safe_moves"],
        "risky_moves": result["risky_moves"],
        "step_logs": result["step_logs"],
    }


@app.post("/api/agent/validate")
def validate_move(req: ValidateRequest):
    try:
        result = validate_graph.invoke(
            {
                "fen": req.fen,
                "retry_count": req.retry_count,
                "error_feedback": None,
                "raw_model_output": req.raw_model_output,
                "ascii_board": "",
                "phase": "",
                "material": "0",
                "threats": [],
                "legal_moves_uci": [],
                "safe_moves": [],
                "risky_moves": [],
                "formatted_prompt": "",
                "selected_move": None,
                "validation_status": "",
                "new_fen": None,
                "step_logs": [],
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    status = result["validation_status"]
    if status == "retry":
        return {
            "status": "retry",
            "retry_count": result["retry_count"],
            "error_feedback": result["error_feedback"],
            "step_logs": result["step_logs"],
        }

    return {
        "status": status,
        "move": result["selected_move"],
        "new_fen": result["new_fen"],
        "step_logs": result["step_logs"],
    }
