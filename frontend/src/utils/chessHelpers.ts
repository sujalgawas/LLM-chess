import { Chess, type PieceSymbol } from "chess.js";

/**
 * Clones a Chess instance while preserving its starting FEN and full move history.
 */
export function cloneChess(source: Chess): Chess {
  const copy = new Chess();
  const pgn = source.pgn();
  if (pgn) {
    copy.loadPgn(pgn);
  } else {
    copy.load(source.fen());
  }
  return copy;
}

export type BoardThemeKey = "green" | "walnut" | "blue";

export const BOARD_THEMES: Record<
  BoardThemeKey,
  { label: string; light: string; dark: string }
> = {
  green: { label: "Classic Green", light: "#eeeed2", dark: "#769656" },
  walnut: { label: "Walnut Wood", light: "#f0d9b5", dark: "#b58863" },
  blue: { label: "Tournament Blue", light: "#dee3e6", dark: "#8ca2ad" },
};

export interface TacticalPreset {
  name: string;
  description: string;
  fen: string;
}

export const TACTICAL_PRESETS: TacticalPreset[] = [
  {
    name: "Starting Position",
    description: "Standard opening (Black to move after 1. e4)",
    fen: "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
  },
  {
    name: "Scholar's Mate Test",
    description: "Defend f7! (Black to move)",
    fen: "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 4 4",
  },
  {
    name: "Back-Rank Puzzle",
    description: "Find the tactical defense/counter (Black to move)",
    fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
  },
];

const PIECE_VALUES: Record<PieceSymbol, number> = {
  p: 1,
  n: 3,
  b: 3,
  r: 5,
  q: 9,
  k: 0,
};

const STARTING_COUNTS: Record<Exclude<PieceSymbol, "k">, number> = {
  q: 1,
  r: 2,
  b: 2,
  n: 2,
  p: 8,
};

const PIECE_UNICODE_WHITE: Record<Exclude<PieceSymbol, "k">, string> = {
  q: "♕",
  r: "♖",
  b: "♗",
  n: "♘",
  p: "♙",
};

const PIECE_UNICODE_BLACK: Record<Exclude<PieceSymbol, "k">, string> = {
  q: "♛",
  r: "♜",
  b: "♝",
  n: "♞",
  p: "♟",
};

export interface MaterialInfo {
  capturedByWhite: string[]; // black pieces captured by white
  capturedByBlack: string[]; // white pieces captured by black
  whiteAdvantage: number; // positive if white is ahead
  blackAdvantage: number; // positive if black is ahead
}

export function getMaterialInfo(game: Chess): MaterialInfo {
  const board = game.board();
  const whiteCounts: Record<PieceSymbol, number> = { p: 0, n: 0, b: 0, r: 0, q: 0, k: 0 };
  const blackCounts: Record<PieceSymbol, number> = { p: 0, n: 0, b: 0, r: 0, q: 0, k: 0 };

  let whiteMat = 0;
  let blackMat = 0;

  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const sq = board[r][c];
      if (!sq) continue;
      if (sq.color === "w") {
        whiteCounts[sq.type]++;
        whiteMat += PIECE_VALUES[sq.type];
      } else {
        blackCounts[sq.type]++;
        blackMat += PIECE_VALUES[sq.type];
      }
    }
  }

  const capturedByWhite: string[] = [];
  const capturedByBlack: string[] = [];

  (["q", "r", "b", "n", "p"] as const).forEach((t) => {
    const missingBlack = Math.max(0, STARTING_COUNTS[t] - blackCounts[t]);
    for (let i = 0; i < missingBlack; i++) {
      capturedByWhite.push(PIECE_UNICODE_BLACK[t]);
    }
    const missingWhite = Math.max(0, STARTING_COUNTS[t] - whiteCounts[t]);
    for (let i = 0; i < missingWhite; i++) {
      capturedByBlack.push(PIECE_UNICODE_WHITE[t]);
    }
  });

  const diff = whiteMat - blackMat;
  return {
    capturedByWhite,
    capturedByBlack,
    whiteAdvantage: diff > 0 ? diff : 0,
    blackAdvantage: diff < 0 ? -diff : 0,
  };
}

/**
 * Extracts candidate UCI or SAN-like move mentions from the <think> trace.
 */
export function extractCandidateMoves(thinkText: string): string[] {
  if (!thinkText) return [];
  const matches = thinkText.match(/\b[a-h][1-8][a-h][1-8][qrbn]?\b/g) ?? [];
  return Array.from(new Set(matches)).slice(0, 6);
}
