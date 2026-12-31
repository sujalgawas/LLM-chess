import chess

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

PIECE_LETTERS = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}

PIECE_ORDER = [
    chess.KING,
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT,
    chess.PAWN,
]


def classify_phase(board: chess.Board) -> str:
    """Opening: >=26 pieces | Middlegame: 13..25 pieces | Endgame: <=12 pieces."""
    n = len(board.piece_map())
    if n >= 26:
        return "opening"
    if n >= 13:
        return "middlegame"
    return "endgame"


def format_piece_list(board: chess.Board, color: chess.Color) -> str:
    """Formats pieces for a side in K, Q, R, B, N, P order (e.g., 'Ke1, Qd1, Ra1')."""
    items: list[str] = []
    for ptype in PIECE_ORDER:
        symbol = PIECE_LETTERS[ptype]
        for sq in sorted(board.pieces(ptype, color)):
            items.append(f"{symbol}{chess.square_name(sq)}")
    return ", ".join(items)


def render_ascii_board(board: chess.Board) -> str:
    """Renders the 8x8 coordinate ASCII grid matching the SFT V3 training prompt."""
    rows = str(board).splitlines()
    ascii_grid = "\n".join(f"{8 - i} | {row}" for i, row in enumerate(rows))
    ascii_grid += "\n  +-----------------\n    a b c d e f g h"
    return ascii_grid


def _min_attacker_value(
    board: chess.Board, by_color: chess.Color, sq: int
) -> int | None:
    attackers = board.attackers(by_color, sq)
    if not attackers:
        return None
    vals = []
    for a in attackers:
        p = board.piece_at(a)
        if p is not None:
            vals.append(PIECE_VALUES[p.piece_type])
    return min(vals) if vals else None


def find_immediate_threats(board: chess.Board, color: chess.Color) -> list[str]:
    """Lists our non-king pieces currently undefended & attacked, or attacked by a weaker piece."""
    opp = not color
    threats: list[tuple[int, str]] = []
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        min_att = _min_attacker_value(board, opp, sq)
        if min_att is None:
            continue
        defended = bool(board.attackers(color, sq))
        pval = PIECE_VALUES[piece.piece_type]
        label = f"{PIECE_LETTERS[piece.piece_type]}{chess.square_name(sq)}"
        if not defended:
            threats.append((pval, f"{label}(undefended)"))
        elif min_att < pval:
            threats.append((pval - min_att, f"{label}(attacked_by_lower)"))
    threats.sort(key=lambda x: -x[0])
    return [t[1] for t in threats[:5]]


def annotate_legal_move(board: chess.Board, move: chess.Move) -> tuple[str, bool, int]:
    """
    Pure 1-ply tactical tagger (NO engine search, <0.05ms per move).
    Returns: (formatted_str, is_hanging, sort_priority)
    """
    us = board.turn
    opp = not us
    moved_piece = board.piece_at(move.from_square)
    moved_type = move.promotion or (
        moved_piece.piece_type if moved_piece else chess.PAWN
    )
    moved_val = PIECE_VALUES[moved_type]

    captured_val = 0
    cap_tag = None
    if board.is_en_passant(move):
        captured_val = 1
        cap_tag = "xP"
    elif board.is_capture(move):
        cap = board.piece_at(move.to_square)
        if cap is not None:
            captured_val = PIECE_VALUES[cap.piece_type]
            cap_tag = f"x{PIECE_LETTERS[cap.piece_type]}"

    after = board.copy()
    after.push(move)

    tags: list[str] = []
    if after.is_checkmate():
        return f"{move.uci()}[MATE]", False, 0

    if cap_tag:
        tags.append(cap_tag)
    if move.promotion:
        tags.append(f"={PIECE_LETTERS[move.promotion]}")
    if after.is_check():
        tags.append("CHK")

    # 1-ply safety check on destination square
    min_recap = _min_attacker_value(after, opp, move.to_square)
    dest_defended = bool(after.attackers(us, move.to_square))

    dest_loss = 0
    if min_recap is not None:
        if not dest_defended:
            dest_loss = moved_val - captured_val
        elif min_recap < moved_val:
            dest_loss = (moved_val - min_recap) - captured_val
        else:
            # Equal or higher recapturer on defended square -> trade
            dest_loss = max(0, moved_val - captured_val - min_recap)

    # Also check if we left another major/minor piece hanging (excluding the destination square)
    other_hang = 0
    for sq, piece in after.piece_map().items():
        if (
            piece.color != us
            or piece.piece_type == chess.KING
            or sq == move.to_square
        ):
            continue
        ma = _min_attacker_value(after, opp, sq)
        if ma is None:
            continue
        pv = PIECE_VALUES[piece.piece_type]
        if not after.attackers(us, sq):
            other_hang = max(other_hang, pv)
        elif ma < pv:
            other_hang = max(other_hang, pv - ma)

    net_other_loss = max(0, other_hang - captured_val)
    is_hanging = (dest_loss >= 2) or (net_other_loss >= 3)

    if is_hanging:
        if dest_loss >= 2:
            tags.append(f"HANGS_{PIECE_LETTERS[moved_type]}")
        else:
            tags.append("LEAVES_HANG")
        priority = 4
    else:
        if captured_val > 0:
            if min_recap is None or captured_val > moved_val:
                tags.append("WIN")
                priority = 1
            else:
                tags.append("TRADE")
                priority = 2
        elif after.is_check() or move.promotion:
            tags.append("SAFE")
            priority = 1
        else:
            priority = 3

    tag_str = f"[{','.join(tags)}]" if tags else ""
    return f"{move.uci()}{tag_str}", is_hanging, priority


def compute_tactical_moves(board: chess.Board) -> tuple[list[str], list[str], list[str]]:
    """
    Tags all legal moves and returns (legal_moves_uci, safe_tagged_moves, risky_tagged_moves).
    """
    safe_moves: list[tuple[int, str, str]] = []
    risky_moves: list[tuple[int, str, str]] = []

    for mv in board.legal_moves:
        formatted, is_hang, prio = annotate_legal_move(board, mv)
        if is_hang:
            risky_moves.append((prio, mv.uci(), formatted))
        else:
            safe_moves.append((prio, mv.uci(), formatted))

    safe_moves.sort(key=lambda x: (x[0], x[1]))
    risky_moves.sort(key=lambda x: (x[0], x[1]))

    legal_uci = [x[1] for x in safe_moves] + [x[1] for x in risky_moves]
    return (
        legal_uci,
        [x[2] for x in safe_moves],
        [x[2] for x in risky_moves],
    )


def compute_material_diff(board: chess.Board) -> str:
    """Returns side-to-move material balance string (e.g., '+3', '0', '-2')."""
    us = board.turn
    our_mat = sum(
        PIECE_VALUES[p.piece_type]
        for p in board.piece_map().values()
        if p.color == us and p.piece_type != chess.KING
    )
    opp_mat = sum(
        PIECE_VALUES[p.piece_type]
        for p in board.piece_map().values()
        if p.color != us and p.piece_type != chess.KING
    )
    mat_diff = our_mat - opp_mat
    return f"+{mat_diff}" if mat_diff > 0 else str(mat_diff)


def render_tagged_board_prompt(
    board: chess.Board,
    safe_moves: list[str] | None = None,
    risky_moves: list[str] | None = None,
    threats: list[str] | None = None,
    error_feedback: str | None = None,
) -> tuple[str, str]:
    """
    Assembles the exact SFT V3 tactical-tagged prompt and returns (formatted_prompt, ascii_board).
    """
    ascii_grid = render_ascii_board(board)
    us = board.turn
    turn = "White" if us == chess.WHITE else "Black"
    phase = classify_phase(board)
    in_check = "Yes" if board.is_check() else "No"
    mat_str = compute_material_diff(board)

    if threats is None:
        threats = find_immediate_threats(board, us)
    threat_str = ", ".join(threats) if threats else "None"

    if safe_moves is None or risky_moves is None:
        _, safe_moves, risky_moves = compute_tactical_moves(board)

    safe_str = " ".join(safe_moves) if safe_moves else "None"
    risky_str = " ".join(risky_moves) if risky_moves else "None"

    prompt = (
        f"Turn: {turn} | Phase: {phase} | Material: {mat_str} | Check: {in_check}\n"
        f"FEN: {board.fen()}\n"
        f"{ascii_grid}\n"
        f"White: {format_piece_list(board, chess.WHITE)}\n"
        f"Black: {format_piece_list(board, chess.BLACK)}\n"
        f"Our threats: {threat_str}\n"
        f"Safe/forcing moves: {safe_str}\n"
        f"Risky/hanging moves: {risky_str}"
    )

    if error_feedback:
        prompt = f"{prompt}\n\n{error_feedback}"

    return prompt, ascii_grid
