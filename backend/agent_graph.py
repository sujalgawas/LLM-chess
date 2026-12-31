import operator
import re
from typing import Annotated, TypedDict

import chess
from langgraph.graph import END, START, StateGraph

try:
    from .chess_utils import (
        classify_phase,
        compute_material_diff,
        compute_tactical_moves,
        find_immediate_threats,
        render_ascii_board,
        render_tagged_board_prompt,
    )
except ImportError:
    from chess_utils import (
        classify_phase,
        compute_material_diff,
        compute_tactical_moves,
        find_immediate_threats,
        render_ascii_board,
        render_tagged_board_prompt,
    )

SYSTEM_PROMPT = (
    "You are a strong chess engine. You are given the board state, current threats, and "
    "1-ply tactical tags for every legal move. Choose the single strongest move and output "
    "ONLY the UCI move inside <move>...</move> tags."
)


class StepLog(TypedDict):
    node: str
    status: str
    detail: str


class ChessAgentState(TypedDict):
    fen: str
    retry_count: int
    error_feedback: str | None
    raw_model_output: str | None
    ascii_board: str
    phase: str
    material: str
    threats: list[str]
    legal_moves_uci: list[str]
    safe_moves: list[str]
    risky_moves: list[str]
    formatted_prompt: str
    selected_move: str | None
    validation_status: str  # "valid" | "retry" | "fallback"
    new_fen: str | None
    step_logs: Annotated[list[StepLog], operator.add]


def board_renderer_node(state: ChessAgentState) -> dict:
    board = chess.Board(state["fen"])
    ascii_board = render_ascii_board(board)
    turn_label = "White" if board.turn == chess.WHITE else "Black"
    in_check = "Yes" if board.is_check() else "No"
    phase = classify_phase(board)
    material = compute_material_diff(board)
    threats = find_immediate_threats(board, board.turn)
    threat_summary = ", ".join(threats) if threats else "None"

    return {
        "ascii_board": ascii_board,
        "phase": phase,
        "material": material,
        "threats": threats,
        "step_logs": [
            {
                "node": "board_renderer_node",
                "status": "completed",
                "detail": (
                    f"{turn_label} ({phase}, mat {material}, check {in_check}) | "
                    f"Threats: {threat_summary}"
                ),
            }
        ],
    }


def legal_moves_node(state: ChessAgentState) -> dict:
    board = chess.Board(state["fen"])
    legal_moves_uci, safe_moves, risky_moves = compute_tactical_moves(board)
    return {
        "legal_moves_uci": legal_moves_uci,
        "safe_moves": safe_moves,
        "risky_moves": risky_moves,
        "step_logs": [
            {
                "node": "legal_moves_node",
                "status": "completed",
                "detail": (
                    f"1-ply tagged {len(legal_moves_uci)} legal moves: "
                    f"{len(safe_moves)} safe/forcing, {len(risky_moves)} risky/hanging"
                ),
            }
        ],
    }


def prompt_assembler_node(state: ChessAgentState) -> dict:
    board = chess.Board(state["fen"])
    formatted_prompt, ascii_board = render_tagged_board_prompt(
        board=board,
        safe_moves=state.get("safe_moves"),
        risky_moves=state.get("risky_moves"),
        threats=state.get("threats"),
        error_feedback=state.get("error_feedback"),
    )
    retry_count = state.get("retry_count", 0)
    detail = (
        f"Assembled SFT V3 tactical prompt with retry feedback (attempt {retry_count + 1})"
        if state.get("error_feedback")
        else "Assembled SFT V3 tactical-tagged prompt"
    )
    return {
        "ascii_board": ascii_board,
        "formatted_prompt": formatted_prompt,
        "step_logs": [
            {
                "node": "prompt_assembler_node",
                "status": "completed",
                "detail": detail,
            }
        ],
    }


def parse_model_output(raw: str) -> str | None:
    move_match = re.search(
        r"<move>\s*([a-h][1-8][a-h][1-8][qrbn]?)\s*</move>", raw, re.IGNORECASE
    )
    if move_match:
        return move_match.group(1).lower()

    # Graceful fallback if model emitted bare UCI without closing tag
    bare_match = re.search(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", raw, re.IGNORECASE)
    return bare_match.group(1).lower() if bare_match else None


def move_validator_node(state: ChessAgentState) -> dict:
    board = chess.Board(state["fen"])
    legal_moves_uci, _, _ = compute_tactical_moves(board)
    raw_output = state.get("raw_model_output") or ""
    retry_count = state.get("retry_count", 0)

    selected_move = parse_model_output(raw_output)

    if selected_move and selected_move in legal_moves_uci:
        board.push_uci(selected_move)
        return {
            "selected_move": selected_move,
            "validation_status": "valid",
            "new_fen": board.fen(),
            "error_feedback": None,
            "step_logs": [
                {
                    "node": "move_validator_node",
                    "status": "completed",
                    "detail": f"Validated legal move: {selected_move}",
                }
            ],
        }

    if retry_count < 2:
        next_retry = retry_count + 1
        feedback = (
            f'Your previous move "{selected_move or "none"}" was illegal or '
            "unparseable. Pick ONLY a legal UCI move from Safe/forcing moves or "
            "Risky/hanging moves above and output ONLY <move>uci</move>."
        )
        return {
            "selected_move": selected_move,
            "validation_status": "retry",
            "retry_count": next_retry,
            "error_feedback": feedback,
            "new_fen": None,
            "step_logs": [
                {
                    "node": "move_validator_node",
                    "status": "retry",
                    "detail": f'Illegal move "{selected_move or "none"}" — retrying ({next_retry}/2)',
                }
            ],
        }

    # Prefer top-priority safe/forcing move if all retries failed
    fallback_move = legal_moves_uci[0] if legal_moves_uci else None
    if fallback_move:
        board.push_uci(fallback_move)
    return {
        "selected_move": fallback_move,
        "validation_status": "fallback",
        "new_fen": board.fen() if fallback_move else state["fen"],
        "error_feedback": None,
        "step_logs": [
            {
                "node": "move_validator_node",
                "status": "fallback",
                "detail": f"Fallback warning: model failed after 2 retries; playing top tagged legal move ({fallback_move})",
            }
        ],
    }


def build_prepare_graph():
    graph = StateGraph(ChessAgentState)
    graph.add_node("board_renderer_node", board_renderer_node)
    graph.add_node("legal_moves_node", legal_moves_node)
    graph.add_node("prompt_assembler_node", prompt_assembler_node)

    graph.add_edge(START, "board_renderer_node")
    graph.add_edge("board_renderer_node", "legal_moves_node")
    graph.add_edge("legal_moves_node", "prompt_assembler_node")
    graph.add_edge("prompt_assembler_node", END)
    return graph.compile()


def build_validate_graph():
    graph = StateGraph(ChessAgentState)
    graph.add_node("move_validator_node", move_validator_node)
    graph.add_edge(START, "move_validator_node")
    graph.add_edge("move_validator_node", END)
    return graph.compile()


prepare_graph = build_prepare_graph()
validate_graph = build_validate_graph()
