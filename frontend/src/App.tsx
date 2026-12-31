import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess, type Square } from "chess.js";
import { Chessboard } from "react-chessboard";
import {
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  FlipVertical2,
  FolderOpen,
  History,
  Loader2,
  Play,
  RotateCcw,
  Settings2,
  Sparkles,
  Trash2,
  Undo2,
  User,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  API_BASE_URL,
  MODEL_HF_URL,
  MODEL_ID,
  MODEL_LABEL,
} from "./config/modelConfig";
import {
  checkWebGPUSupport,
  clearModelCache,
  getEngine,
  initWebLLMEngine,
  type WebGPUStatus,
} from "./services/webllmService";
import {
  BOARD_THEMES,
  type BoardThemeKey,
  cloneChess,
  getMaterialInfo,
  TACTICAL_PRESETS,
} from "./utils/chessHelpers";
import {
  playCaptureSound,
  playCastleSound,
  playCheckSound,
  playGameOverSound,
  playMoveSound,
} from "./utils/chessSounds";

interface StepLog {
  node: string;
  status: string;
  detail: string;
}

const PIPELINE_NODES = [
  { id: "board_renderer_node", label: "Board" },
  { id: "legal_moves_node", label: "Legal Moves" },
  { id: "prompt_assembler_node", label: "Prompt" },
  { id: "llm_reasoning_node", label: "WebLLM" },
  { id: "move_validator_node", label: "Validate" },
] as const;

export function App() {
  const [game, setGame] = useState(() => new Chess());
  const [playerColor, setPlayerColor] = useState<"w" | "b">("w");
  const [boardOrientation, setBoardOrientation] = useState<"white" | "black">("white");
  const [boardTheme, setBoardTheme] = useState<BoardThemeKey>("green");
  const [soundEnabled, setSoundEnabled] = useState(true);

  const aiColor: "w" | "b" = playerColor === "w" ? "b" : "w";

  // Click-to-move & highlights
  const [selectedSquare, setSelectedSquare] = useState<Square | null>(null);
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null);
  const [pendingPromotion, setPendingPromotion] = useState<{
    from: Square;
    to: Square;
  } | null>(null);

  // FEN Popover
  const [showFenPopover, setShowFenPopover] = useState(false);
  const [fenInput, setFenInput] = useState("");
  const [fenError, setFenError] = useState<string | null>(null);

  // WebGPU & Model state
  const [webGpuStatus, setWebGpuStatus] = useState<WebGPUStatus | null>(null);
  const [showModelSettings, setShowModelSettings] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [modelDeleting, setModelDeleting] = useState(false);
  const [modelReady, setModelReady] = useState(false);
  const [loadProgress, setLoadProgress] = useState(0);
  const [loadText, setLoadText] = useState("Not loaded");
  const [modelError, setModelError] = useState<string | null>(null);

  // Agent Inspector state
  const [isAiThinking, setIsAiThinking] = useState(false);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [completedNodes, setCompletedNodes] = useState<string[]>([]);
  const [nodeTimingsMs, setNodeTimingsMs] = useState<Record<string, number>>({});
  const [stepLogs, setStepLogs] = useState<StepLog[]>([]);
  const [formattedPrompt, setFormattedPrompt] = useState("");
  const [showPromptDrawer, setShowPromptDrawer] = useState(false);
  const [tacticalContext, setTacticalContext] = useState<{
    phase: string;
    material: string;
    threats: string[];
    safeMoves: string[];
    riskyMoves: string[];
  } | null>(null);
  const [rawModelOutput, setRawModelOutput] = useState("");
  const [selectedMove, setSelectedMove] = useState<string | null>(null);
  const [rightTab, setRightTab] = useState<"thinking" | "history">("thinking");
  const [copiedPgn, setCopiedPgn] = useState(false);

  const moveHistoryRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    checkWebGPUSupport().then(setWebGpuStatus);
  }, []);

  useEffect(() => {
    if (rightTab === "history" && moveHistoryRef.current) {
      moveHistoryRef.current.scrollTop = moveHistoryRef.current.scrollHeight;
    }
  }, [game, rightTab]);

  const themeColors = BOARD_THEMES[boardTheme];
  const material = useMemo(() => getMaterialInfo(game), [game]);

  const triggerSoundForMove = useCallback(
    (nextGame: Chess, flags: string) => {
      if (!soundEnabled) return;
      if (nextGame.isGameOver()) {
        playGameOverSound();
      } else if (nextGame.inCheck()) {
        playCheckSound();
      } else if (flags.includes("k") || flags.includes("q")) {
        playCastleSound();
      } else if (flags.includes("c") || flags.includes("e")) {
        playCaptureSound();
      } else {
        playMoveSound();
      }
    },
    [soundEnabled]
  );

  const handleDeleteModel = useCallback(async () => {
    if (modelLoading || modelDeleting) return;
    setModelDeleting(true);
    setModelError(null);
    try {
      await clearModelCache();
      setModelReady(false);
      setLoadProgress(0);
      setLoadText("Model deleted from cache");
    } catch (err) {
      setModelError(
        err instanceof Error ? err.message : "Failed to delete cached model."
      );
    } finally {
      setModelDeleting(false);
    }
  }, [modelLoading, modelDeleting]);

  const handleLoadModel = useCallback(async () => {
    setModelError(null);
    setModelLoading(true);
    setModelReady(false);
    setLoadProgress(0);
    setLoadText("Initializing...");

    try {
      await initWebLLMEngine((report) => {
        setLoadProgress(Math.round((report.progress ?? 0) * 100));
        setLoadText(report.text || "Loading...");
      });
      setModelReady(true);
      setLoadProgress(100);
      setLoadText("Ready");
    } catch (err) {
      console.error("WebLLM load error:", err);
      const message =
        err instanceof Error ? err.message : typeof err === "string" ? err : JSON.stringify(err);
      setModelError(message || "Failed to load model.");
      setLoadText("Failed");
      setShowModelSettings(true);
    } finally {
      setModelLoading(false);
    }
  }, []);

  const runAiTurn = useCallback(
    async (boardBeforeAi: Chess) => {
      const currentFen = boardBeforeAi.fen();
      const engine = getEngine();
      if (!engine) {
        setModelError("Load the WebLLM model first before AI can move.");
        return;
      }

      setIsAiThinking(true);
      setActiveNode("board_renderer_node");
      setCompletedNodes([]);
      setNodeTimingsMs({});
      setStepLogs([]);
      setTacticalContext(null);
      setRawModelOutput("");
      setSelectedMove(null);

      try {
        let retryCount = 0;
        let errorFeedback: string | null = null;
        const allLogs: StepLog[] = [];

        while (retryCount <= 2) {
          const tPrepStart = performance.now();
          setActiveNode("prompt_assembler_node");
          const prepRes = await fetch(`${API_BASE_URL}/api/agent/prepare`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              fen: currentFen,
              retry_count: retryCount,
              error_feedback: errorFeedback,
            }),
          });
          if (!prepRes.ok) {
            throw new Error(`Backend /prepare error (${prepRes.status})`);
          }
          const prepData = await prepRes.json();
          const prepMs = Math.round(performance.now() - tPrepStart);

          allLogs.push(...(prepData.step_logs ?? []));
          setStepLogs([...allLogs]);
          setFormattedPrompt(prepData.formatted_prompt ?? "");
          setTacticalContext({
            phase: prepData.phase ?? "",
            material: prepData.material ?? "0",
            threats: prepData.threats ?? [],
            safeMoves: prepData.safe_moves ?? [],
            riskyMoves: prepData.risky_moves ?? [],
          });
          setNodeTimingsMs((prev) => ({
            ...prev,
            board_renderer_node: Math.max(1, Math.round(prepMs * 0.3)),
            legal_moves_node: Math.max(1, Math.round(prepMs * 0.3)),
            prompt_assembler_node: Math.max(1, Math.round(prepMs * 0.4)),
          }));
          setCompletedNodes((prev) => [
            ...new Set([
              ...prev,
              "board_renderer_node",
              "legal_moves_node",
              "prompt_assembler_node",
            ]),
          ]);

          const tLlmStart = performance.now();
          setActiveNode("llm_reasoning_node");
          const stream = await engine.chat.completions.create({
            messages: [
              { role: "system", content: prepData.system_prompt },
              { role: "user", content: prepData.formatted_prompt },
            ],
            stream: true,
            temperature: 0.1,
            max_tokens: 32,
          });

          let rawOutput = "";
          for await (const chunk of stream) {
            const delta = chunk.choices[0]?.delta?.content ?? "";
            if (delta) {
              rawOutput += delta;
              setRawModelOutput(rawOutput);
            }
          }
          const llmMs = Math.round(performance.now() - tLlmStart);
          setNodeTimingsMs((prev) => ({ ...prev, llm_reasoning_node: llmMs }));
          setCompletedNodes((prev) => [...new Set([...prev, "llm_reasoning_node"])]);

          const tValStart = performance.now();
          setActiveNode("move_validator_node");
          const valRes = await fetch(`${API_BASE_URL}/api/agent/validate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              fen: currentFen,
              raw_model_output: rawOutput,
              retry_count: retryCount,
            }),
          });
          if (!valRes.ok) {
            throw new Error(`Backend /validate error (${valRes.status})`);
          }
          const valData = await valRes.json();
          const valMs = Math.round(performance.now() - tValStart);
          setNodeTimingsMs((prev) => ({ ...prev, move_validator_node: valMs }));

          allLogs.push(...(valData.step_logs ?? []));
          setStepLogs([...allLogs]);

          if (valData.status === "retry") {
            retryCount = valData.retry_count;
            errorFeedback = valData.error_feedback;
            continue;
          }

          setCompletedNodes((prev) => [...new Set([...prev, "move_validator_node"])]);
          setSelectedMove(valData.move ?? null);

          if (valData.move && valData.new_fen) {
            const nextBoard = cloneChess(boardBeforeAi);
            const from = valData.move.slice(0, 2);
            const to = valData.move.slice(2, 4);
            const promotion = valData.move.length > 4 ? valData.move[4] : undefined;
            const moveObj = nextBoard.move({ from, to, promotion });
            setGame(nextBoard);
            setLastMove({ from, to });
            triggerSoundForMove(nextBoard, moveObj?.flags ?? "");
          }
          break;
        }

        setActiveNode(null);
      } catch (err) {
        setModelError(
          err instanceof Error ? err.message : "Agent execution failed."
        );
      } finally {
        setIsAiThinking(false);
      }
    },
    [triggerSoundForMove]
  );

  const executeHumanMove = useCallback(
    (from: Square, to: Square, promotion?: "q" | "r" | "b" | "n") => {
      const nextGame = cloneChess(game);
      try {
        const move = nextGame.move({ from, to, promotion });
        if (!move) return false;
        setGame(nextGame);
        setSelectedSquare(null);
        setPendingPromotion(null);
        setLastMove({ from, to });
        triggerSoundForMove(nextGame, move.flags);

        if (!nextGame.isGameOver() && nextGame.turn() === aiColor && modelReady) {
          void runAiTurn(nextGame);
        }
        return true;
      } catch {
        return false;
      }
    },
    [aiColor, game, modelReady, runAiTurn, triggerSoundForMove]
  );

  const isPromotionMove = useCallback(
    (from: Square, to: Square) => {
      const piece = game.get(from);
      if (!piece || piece.type !== "p") return false;
      return (piece.color === "w" && to[1] === "8") || (piece.color === "b" && to[1] === "1");
    },
    [game]
  );

  const onPieceDrop = ({
    sourceSquare,
    targetSquare,
  }: {
    piece: unknown;
    sourceSquare: string;
    targetSquare: string | null;
  }) => {
    if (!targetSquare || isAiThinking || game.isGameOver() || game.turn() !== playerColor) {
      return false;
    }
    const from = sourceSquare as Square;
    const to = targetSquare as Square;

    if (isPromotionMove(from, to)) {
      const legal = game
        .moves({ square: from, verbose: true })
        .some((m) => m.to === to);
      if (!legal) return false;
      setPendingPromotion({ from, to });
      return true;
    }

    return executeHumanMove(from, to);
  };

  const onSquareClick = ({ square }: { piece: unknown; square: string }) => {
    if (isAiThinking || game.isGameOver() || game.turn() !== playerColor) return;
    const sq = square as Square;

    if (selectedSquare) {
      if (selectedSquare === sq) {
        setSelectedSquare(null);
        return;
      }
      const legalTargets = game
        .moves({ square: selectedSquare, verbose: true })
        .map((m) => m.to);
      if (legalTargets.includes(sq)) {
        if (isPromotionMove(selectedSquare, sq)) {
          setPendingPromotion({ from: selectedSquare, to: sq });
          return;
        }
        executeHumanMove(selectedSquare, sq);
        return;
      }
    }

    const piece = game.get(sq);
    if (piece && piece.color === playerColor) {
      setSelectedSquare(sq);
    } else {
      setSelectedSquare(null);
    }
  };

  // Build Chess.com-style squareStyles (last move, check glow, legal dots)
  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};

    if (lastMove) {
      styles[lastMove.from] = { backgroundColor: "rgba(255, 255, 51, 0.4)" };
      styles[lastMove.to] = { backgroundColor: "rgba(255, 255, 51, 0.4)" };
    }

    if (game.inCheck()) {
      const board = game.board();
      const turn = game.turn();
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const p = board[r][c];
          if (p && p.type === "k" && p.color === turn) {
            styles[p.square] = {
              ...styles[p.square],
              background:
                "radial-gradient(circle, rgba(239,68,68,0.85) 0%, rgba(239,68,68,0.35) 55%, transparent 75%)",
            };
          }
        }
      }
    }

    if (selectedSquare) {
      styles[selectedSquare] = {
        ...styles[selectedSquare],
        backgroundColor: "rgba(255, 255, 51, 0.5)",
      };
      const moves = game.moves({ square: selectedSquare, verbose: true });
      for (const m of moves) {
        const targetPiece = game.get(m.to);
        if (targetPiece) {
          styles[m.to] = {
            ...styles[m.to],
            background:
              "radial-gradient(circle, transparent 62%, rgba(0, 0, 0, 0.28) 65%)",
          };
        } else {
          styles[m.to] = {
            ...styles[m.to],
            background:
              "radial-gradient(circle, rgba(0, 0, 0, 0.24) 22%, transparent 25%)",
          };
        }
      }
    }

    return styles;
  }, [game, lastMove, selectedSquare]);

  const handleNewGame = () => {
    const fresh = new Chess();
    setGame(fresh);
    setSelectedSquare(null);
    setLastMove(null);
    setPendingPromotion(null);
    setStepLogs([]);
    setTacticalContext(null);
    setRawModelOutput("");
    setSelectedMove(null);
    setCompletedNodes([]);
    setActiveNode(null);
    setNodeTimingsMs({});
    if (playerColor === "b" && modelReady) {
      void runAiTurn(fresh);
    }
  };

  const handleSelectPlayerColor = (side: "w" | "b") => {
    if (isAiThinking || side === playerColor) return;
    const nextAiColor = side === "w" ? "b" : "w";
    setPlayerColor(side);
    setBoardOrientation(side === "w" ? "white" : "black");
    setSelectedSquare(null);
    setPendingPromotion(null);
    if (!game.isGameOver() && game.turn() === nextAiColor && modelReady) {
      void runAiTurn(game);
    }
  };

  const handleUndoMove = () => {
    if (isAiThinking) return;
    const next = cloneChess(game);
    const undone = next.undo();
    if (!undone) return;
    // Take back full turn (AI + Human) when undoing an AI move
    if (undone.color === aiColor && next.history().length > 0) {
      next.undo();
    }
    setGame(next);
    setSelectedSquare(null);
    setPendingPromotion(null);
    const verboseHistory = next.history({ verbose: true });
    const prevMove = verboseHistory[verboseHistory.length - 1];
    setLastMove(prevMove ? { from: prevMove.from, to: prevMove.to } : null);
  };

  const handleLoadFen = (fenToLoad: string) => {
    const trimmed = fenToLoad.trim();
    if (!trimmed) return;
    try {
      const loaded = new Chess(trimmed);
      setGame(loaded);
      setSelectedSquare(null);
      setLastMove(null);
      setFenError(null);
      setShowFenPopover(false);
      if (loaded.turn() === aiColor && !loaded.isGameOver() && modelReady) {
        void runAiTurn(loaded);
      }
    } catch {
      setFenError("Invalid FEN string.");
    }
  };

  // Pair move history for 2-column algebraic display
  const movePairs = useMemo(() => {
    const history = game.history();
    const pairs: Array<{ num: number; white: string; black?: string }> = [];
    for (let i = 0; i < history.length; i += 2) {
      pairs.push({
        num: Math.floor(i / 2) + 1,
        white: history[i],
        black: history[i + 1],
      });
    }
    return pairs;
  }, [game]);

  const handleCopyPgn = async () => {
    await navigator.clipboard.writeText(game.pgn());
    setCopiedPgn(true);
    setTimeout(() => setCopiedPgn(false), 1500);
  };

  const gameOverResult = useMemo(() => {
    if (!game.isGameOver()) return null;
    if (game.isCheckmate()) {
      const winningColor = game.turn() === "w" ? "b" : "w";
      const colorName = winningColor === "w" ? "White" : "Black";
      const roleName = winningColor === playerColor ? "You" : "AI";
      return { title: "Checkmate!", subtitle: `${colorName} (${roleName}) wins the game.` };
    }
    if (game.isStalemate()) {
      return { title: "Stalemate", subtitle: "Game drawn by stalemate." };
    }
    return { title: "Draw", subtitle: "Game ended in a draw." };
  }, [game, playerColor]);

  const aiBar = (
    <PlayerBar
      name={`${MODEL_LABEL} (${aiColor === "w" ? "White" : "Black"})`}
      isAi
      active={!game.isGameOver() && game.turn() === aiColor}
      thinking={isAiThinking}
      captured={aiColor === "w" ? material.capturedByWhite : material.capturedByBlack}
      advantage={aiColor === "w" ? material.whiteAdvantage : material.blackAdvantage}
    />
  );

  const humanBar = (
    <PlayerBar
      name={`You (${playerColor === "w" ? "White" : "Black"})`}
      isAi={false}
      active={!game.isGameOver() && game.turn() === playerColor}
      thinking={false}
      captured={playerColor === "w" ? material.capturedByWhite : material.capturedByBlack}
      advantage={playerColor === "w" ? material.whiteAdvantage : material.blackAdvantage}
    />
  );

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        minHeight: "100vh",
        maxWidth: "1380px",
        margin: "0 auto",
        padding: "12px 18px",
        gap: "12px",
      }}
    >
      {/* SLEEK SINGLE-ROW TOP NAVBAR */}
      <header
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "12px",
          padding: "8px 14px",
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: "10px",
          position: "relative",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <Bot size={20} color="var(--accent)" />
          <span style={{ fontWeight: 700, fontSize: "15px" }}>Chess-LLM</span>
          <span
            style={{
              fontSize: "11px",
              color: "var(--muted)",
              padding: "2px 7px",
              borderRadius: "999px",
              background: "var(--surface-alt)",
              border: "1px solid var(--border)",
            }}
          >
            WebGPU + LangGraph
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          {/* Board Theme Selector */}
          <select
            value={boardTheme}
            onChange={(e) => setBoardTheme(e.target.value as BoardThemeKey)}
            aria-label="Board Theme"
            style={{
              background: "var(--surface-alt)",
              color: "var(--text)",
              border: "1px solid var(--border)",
              borderRadius: "7px",
              padding: "5px 8px",
              fontSize: "12px",
              cursor: "pointer",
            }}
          >
            {Object.entries(BOARD_THEMES).map(([key, val]) => (
              <option key={key} value={key}>
                {val.label}
              </option>
            ))}
          </select>

          {/* Compact WebGPU Status Pill */}
          <button
            type="button"
            onClick={() => setShowModelSettings((v) => !v)}
            title={webGpuStatus?.adapterName || webGpuStatus?.reason || "WebGPU Status"}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
              padding: "5px 10px",
              borderRadius: "999px",
              fontSize: "12px",
              background: "var(--surface-alt)",
              border: `1px solid ${
                webGpuStatus?.supported === false ? "var(--danger)" : "var(--border)"
              }`,
              color: "var(--text)",
              cursor: "pointer",
            }}
          >
            <Cpu size={13} color={webGpuStatus?.supported ? "var(--accent)" : "var(--danger)"} />
            <span>
              {webGpuStatus === null
                ? "WebGPU..."
                : webGpuStatus.supported
                ? "WebGPU Ready"
                : "No WebGPU"}
            </span>
          </button>

          {/* Model Settings Popover Toggle */}
          <button
            type="button"
            onClick={() => setShowModelSettings((v) => !v)}
            style={iconButtonStyle}
            title="Model Settings"
          >
            <Settings2 size={14} />
            <span style={{ fontSize: "12px" }}>{MODEL_LABEL}</span>
          </button>

          {/* Load Model Button */}
          <button
            type="button"
            onClick={handleLoadModel}
            disabled={modelLoading || modelDeleting}
            style={{
              ...iconButtonStyle,
              background: modelReady ? "var(--accent-soft)" : "var(--accent)",
              color: modelReady ? "var(--accent)" : "#111",
              borderColor: "var(--accent)",
              fontWeight: 600,
              opacity: modelLoading || modelDeleting ? 0.6 : 1,
            }}
          >
            {modelLoading ? (
              <>
                <Loader2 size={14} className="spin" />
                {loadProgress}%
              </>
            ) : modelReady ? (
              <>
                <Check size={14} />
                Model Ready
              </>
            ) : (
              "Load Model"
            )}
          </button>

          {/* Delete Cached Model Button */}
          <button
            type="button"
            onClick={() => void handleDeleteModel()}
            disabled={modelLoading || modelDeleting}
            title="Unload & delete downloaded model from browser cache"
            style={{
              ...iconButtonStyle,
              color: "var(--danger)",
              borderColor: "rgba(239, 68, 68, 0.4)",
              opacity: modelLoading || modelDeleting ? 0.6 : 1,
            }}
          >
            {modelDeleting ? (
              <Loader2 size={14} className="spin" />
            ) : (
              <Trash2 size={14} />
            )}
            <span style={{ fontSize: "12px" }}>Delete Model</span>
          </button>
        </div>

        {/* Collapsible Model Settings Popover */}
        {showModelSettings && (
          <div
            style={{
              position: "absolute",
              top: "54px",
              right: "14px",
              zIndex: 30,
              width: "340px",
              background: "var(--surface)",
              border: "1px solid var(--border)",
              borderRadius: "10px",
              padding: "12px",
              boxShadow: "0 12px 30px rgba(0,0,0,0.45)",
              display: "flex",
              flexDirection: "column",
              gap: "8px",
              fontSize: "12px",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
              <span style={{ fontWeight: 600 }}>WebGPU & Model Config</span>
              <div style={{ display: "flex", gap: "6px" }}>
                <button
                  type="button"
                  onClick={() => void handleDeleteModel()}
                  disabled={modelLoading || modelDeleting}
                  style={{
                    ...iconButtonStyle,
                    padding: "3px 8px",
                    fontSize: "11px",
                    color: "var(--danger)",
                  }}
                >
                  {modelDeleting ? "Deleting..." : "Delete Model"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setWebGpuStatus(null);
                    void checkWebGPUSupport().then(setWebGpuStatus);
                  }}
                  style={{
                    ...iconButtonStyle,
                    padding: "3px 8px",
                    fontSize: "11px",
                  }}
                >
                  Re-check WebGPU
                </button>
              </div>
            </div>
            {webGpuStatus && !webGpuStatus.supported && (
              <div
                style={{
                  color: "var(--danger)",
                  fontSize: "11px",
                  background: "rgba(239, 68, 68, 0.1)",
                  border: "1px solid rgba(239, 68, 68, 0.35)",
                  padding: "6px 8px",
                  borderRadius: "6px",
                }}
              >
                {webGpuStatus.reason}
              </div>
            )}
            <div style={{ color: "var(--muted)" }}>
              Model ID: <code>{MODEL_ID}</code>
            </div>
            <div style={{ color: "var(--muted)", fontSize: "11px", wordBreak: "break-all" }}>
              Repo: <code>{MODEL_HF_URL}</code>
            </div>
            {(modelLoading || modelReady) && (
              <div style={{ color: "var(--muted)", fontSize: "11px" }}>
                Status: {loadText} ({loadProgress}%)
              </div>
            )}
            {modelError && (
              <div style={{ color: "var(--danger)", fontSize: "11px" }}>
                {modelError}
              </div>
            )}
          </div>
        )}
      </header>

      {/* MAIN SPLIT WORKSPACE */}
      <main
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(360px, 500px) 1fr",
          gap: "16px",
          flex: 1,
          alignItems: "start",
        }}
      >
        {/* LEFT COLUMN: Player Bars + Chessboard + Toolbar */}
        <section
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "8px",
          }}
        >
          {boardOrientation === "white" ? aiBar : humanBar}

          {/* Board Container with Overlays */}
          <div style={{ position: "relative", width: "100%", maxWidth: "500px" }}>
            <Chessboard
              options={{
                position: game.fen(),
                onPieceDrop,
                onSquareClick,
                squareStyles,
                boardOrientation,
                allowDragging: !isAiThinking && game.turn() === playerColor && !game.isGameOver(),
                lightSquareStyle: { backgroundColor: themeColors.light },
                darkSquareStyle: { backgroundColor: themeColors.dark },
              }}
            />

            {/* Promotion Modal */}
            {pendingPromotion && (
              <div style={overlayBackdropStyle}>
                <div style={modalCardStyle}>
                  <div style={{ fontWeight: 600, fontSize: "14px", marginBottom: "10px" }}>
                    Choose Promotion Piece
                  </div>
                  <div style={{ display: "flex", gap: "8px" }}>
                    {(
                      [
                        { p: "q", label: "♕ Queen" },
                        { p: "r", label: "♖ Rook" },
                        { p: "b", label: "♗ Bishop" },
                        { p: "n", label: "♘ Knight" },
                      ] as const
                    ).map((item) => (
                      <button
                        key={item.p}
                        type="button"
                        onClick={() =>
                          executeHumanMove(
                            pendingPromotion.from,
                            pendingPromotion.to,
                            item.p
                          )
                        }
                        style={iconButtonStyle}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Game Over Overlay */}
            {gameOverResult && (
              <div style={overlayBackdropStyle}>
                <div style={modalCardStyle}>
                  <div style={{ fontWeight: 700, fontSize: "18px" }}>
                    {gameOverResult.title}
                  </div>
                  <div style={{ color: "var(--muted)", fontSize: "13px", margin: "6px 0 14px" }}>
                    {gameOverResult.subtitle}
                  </div>
                  <button
                    type="button"
                    onClick={handleNewGame}
                    style={{
                      ...iconButtonStyle,
                      background: "var(--accent)",
                      color: "#111",
                      borderColor: "var(--accent)",
                      fontWeight: 600,
                      padding: "8px 16px",
                    }}
                  >
                    <RotateCcw size={14} />
                    Play Again
                  </button>
                </div>
              </div>
            )}
          </div>

          {boardOrientation === "white" ? humanBar : aiBar}

          {/* Compact Icon Toolbar */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "6px",
              position: "relative",
            }}
          >
            <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
              <button type="button" onClick={handleNewGame} style={iconButtonStyle} title="New Game">
                <RotateCcw size={14} />
                New
              </button>
              <button
                type="button"
                onClick={handleUndoMove}
                disabled={isAiThinking || game.history().length === 0}
                style={{
                  ...iconButtonStyle,
                  opacity: isAiThinking || game.history().length === 0 ? 0.45 : 1,
                }}
                title="Undo last full turn"
              >
                <Undo2 size={14} />
                Undo
              </button>
              <button
                type="button"
                onClick={() =>
                  setBoardOrientation((o) => (o === "white" ? "black" : "white"))
                }
                style={iconButtonStyle}
                title="Flip Board"
              >
                <FlipVertical2 size={14} />
                Flip
              </button>
              <button
                type="button"
                onClick={() => setSoundEnabled((s) => !s)}
                style={iconButtonStyle}
                title="Toggle Sound"
              >
                {soundEnabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
              </button>
              <button
                type="button"
                onClick={() => setShowFenPopover((v) => !v)}
                style={iconButtonStyle}
                title="Load FEN / Position"
              >
                <FolderOpen size={14} />
                FEN
              </button>
              <div
                style={{
                  display: "inline-flex",
                  border: "1px solid var(--border)",
                  borderRadius: "7px",
                  overflow: "hidden",
                }}
                title="Choose which side you play"
              >
                <button
                  type="button"
                  onClick={() => handleSelectPlayerColor("w")}
                  disabled={isAiThinking}
                  style={{
                    border: "none",
                    padding: "6px 9px",
                    fontSize: "12px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background:
                      playerColor === "w" ? "var(--accent-soft)" : "var(--surface-alt)",
                    color: playerColor === "w" ? "var(--accent)" : "var(--muted)",
                  }}
                >
                  White
                </button>
                <button
                  type="button"
                  onClick={() => handleSelectPlayerColor("b")}
                  disabled={isAiThinking}
                  style={{
                    border: "none",
                    borderLeft: "1px solid var(--border)",
                    padding: "6px 9px",
                    fontSize: "12px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background:
                      playerColor === "b" ? "var(--accent-soft)" : "var(--surface-alt)",
                    color: playerColor === "b" ? "var(--accent)" : "var(--muted)",
                  }}
                >
                  Black
                </button>
              </div>
            </div>

            {game.turn() === aiColor && !game.isGameOver() && modelReady && !isAiThinking && (
              <button
                type="button"
                onClick={() => void runAiTurn(game)}
                style={{
                  ...iconButtonStyle,
                  background: "var(--accent-soft)",
                  borderColor: "var(--accent)",
                  color: "var(--accent)",
                }}
              >
                <Play size={14} />
                Run AI
              </button>
            )}

            {/* FEN Popover */}
            {showFenPopover && (
              <div
                style={{
                  position: "absolute",
                  bottom: "42px",
                  left: 0,
                  zIndex: 25,
                  width: "100%",
                  background: "var(--surface)",
                  border: "1px solid var(--border)",
                  borderRadius: "10px",
                  padding: "10px",
                  boxShadow: "0 12px 30px rgba(0,0,0,0.45)",
                  display: "flex",
                  flexDirection: "column",
                  gap: "6px",
                }}
              >
                <div style={{ display: "flex", gap: "6px" }}>
                  <input
                    type="text"
                    value={fenInput}
                    onChange={(e) => setFenInput(e.target.value)}
                    placeholder="Paste FEN string..."
                    style={{
                      flex: 1,
                      background: "var(--bg)",
                      border: "1px solid var(--border)",
                      borderRadius: "6px",
                      padding: "6px 8px",
                      color: "var(--text)",
                      fontSize: "12px",
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => handleLoadFen(fenInput)}
                    style={iconButtonStyle}
                  >
                    Load
                  </button>
                </div>
                {fenError && (
                  <span style={{ color: "var(--danger)", fontSize: "11px" }}>
                    {fenError}
                  </span>
                )}
              </div>
            )}
          </div>
        </section>

        {/* RIGHT PANEL: Compact LangGraph Stepper + Tabbed Inspector */}
        <section
          style={{
            background: "var(--surface)",
            border: "1px solid var(--border)",
            borderRadius: "10px",
            padding: "14px",
            display: "flex",
            flexDirection: "column",
            gap: "12px",
            minHeight: "560px",
            maxHeight: "calc(100vh - 96px)",
          }}
        >
          {/* Top Section: Compact LangGraph Pipeline Stepper */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "8px",
              paddingBottom: "10px",
              borderBottom: "1px solid var(--border)",
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "8px",
              }}
            >
              <span style={{ fontSize: "12px", fontWeight: 600, color: "var(--muted)" }}>
                LANGGRAPH PIPELINE
              </span>
              {formattedPrompt && (
                <button
                  type="button"
                  onClick={() => setShowPromptDrawer((v) => !v)}
                  style={{
                    background: "transparent",
                    border: "none",
                    color: "var(--info)",
                    fontSize: "12px",
                    cursor: "pointer",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "4px",
                    padding: 0,
                  }}
                >
                  {showPromptDrawer ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  Inspect ASCII Prompt
                </button>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
              {PIPELINE_NODES.map((node, idx) => {
                const isActive = activeNode === node.id;
                const isDone = completedNodes.includes(node.id) && !isActive;
                const ms = nodeTimingsMs[node.id];
                return (
                  <div
                    key={node.id}
                    style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}
                  >
                    <div
                      className={isActive ? "stepper-pulse" : undefined}
                      style={{
                        display: "inline-flex",
                        alignItems: "center",
                        gap: "5px",
                        padding: "4px 9px",
                        borderRadius: "999px",
                        fontSize: "11px",
                        fontWeight: 500,
                        border: `1px solid ${
                          isActive || isDone ? "var(--accent)" : "var(--border)"
                        }`,
                        background: isActive
                          ? "var(--accent-soft)"
                          : isDone
                          ? "rgba(129, 182, 76, 0.12)"
                          : "var(--surface-alt)",
                        color: isActive || isDone ? "var(--accent)" : "var(--muted)",
                      }}
                    >
                      {isDone && <CheckCircle2 size={12} />}
                      <span>{node.label}</span>
                      {ms !== undefined && (
                        <span style={{ opacity: 0.75, fontSize: "10px" }}>{ms}ms</span>
                      )}
                    </div>
                    {idx < PIPELINE_NODES.length - 1 && (
                      <span style={{ color: "var(--border)", fontSize: "12px" }}>→</span>
                    )}
                  </div>
                );
              })}
            </div>

            {showPromptDrawer && formattedPrompt && (
              <pre
                style={{
                  margin: 0,
                  padding: "10px",
                  borderRadius: "8px",
                  background: "var(--bg)",
                  border: "1px solid var(--border)",
                  fontSize: "11px",
                  lineHeight: 1.4,
                  maxHeight: "160px",
                  overflow: "auto",
                  color: "var(--muted)",
                }}
              >
                {formattedPrompt}
              </pre>
            )}
          </div>

          {/* Tabs: AI Thinking | Move History */}
          <div style={{ display: "flex", gap: "6px" }}>
            <button
              type="button"
              onClick={() => setRightTab("thinking")}
              style={{
                ...tabButtonStyle,
                background:
                  rightTab === "thinking" ? "var(--surface-alt)" : "transparent",
                color: rightTab === "thinking" ? "var(--text)" : "var(--muted)",
                borderColor:
                  rightTab === "thinking" ? "var(--border)" : "transparent",
              }}
            >
              <Sparkles size={14} color="var(--accent)" />
              Tactical Analysis
            </button>
            <button
              type="button"
              onClick={() => setRightTab("history")}
              style={{
                ...tabButtonStyle,
                background:
                  rightTab === "history" ? "var(--surface-alt)" : "transparent",
                color: rightTab === "history" ? "var(--text)" : "var(--muted)",
                borderColor:
                  rightTab === "history" ? "var(--border)" : "transparent",
              }}
            >
              <History size={14} color="var(--info)" />
              Move History ({game.history().length})
            </button>
          </div>

          {/* TAB CONTENT */}
          {rightTab === "thinking" ? (
            <div
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                gap: "10px",
                overflowY: "auto",
              }}
            >
              {tacticalContext || rawModelOutput || selectedMove ? (
                <div
                  style={{
                    background: "var(--surface-alt)",
                    border: "1px solid var(--border)",
                    borderRadius: "8px",
                    padding: "14px",
                    display: "flex",
                    flexDirection: "column",
                    gap: "12px",
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      flexWrap: "wrap",
                      gap: "8px",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                      <span style={{ fontSize: "12px", fontWeight: 600, color: "var(--muted)" }}>
                        SFT V3 1-PLY TACTICAL TAGGER
                      </span>
                      {tacticalContext?.phase && (
                        <span style={tagChipStyle}>
                          {tacticalContext.phase} | mat {tacticalContext.material}
                        </span>
                      )}
                    </div>
                    {selectedMove && (
                      <span
                        style={{
                          padding: "4px 10px",
                          borderRadius: "999px",
                          background: "var(--accent-soft)",
                          border: "1px solid var(--accent)",
                          color: "var(--accent)",
                          fontWeight: 700,
                          fontSize: "12px",
                        }}
                      >
                        Chosen Move: {selectedMove}
                      </span>
                    )}
                  </div>

                  {rawModelOutput && (
                    <div style={{ fontSize: "12px", color: "var(--muted)" }}>
                      Model output: <code style={{ color: "var(--text)" }}>{rawModelOutput.trim()}</code>
                    </div>
                  )}

                  {tacticalContext && (
                    <>
                      <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                        <span style={{ fontSize: "11px", fontWeight: 600, color: "var(--warning)" }}>
                          OUR THREATS
                        </span>
                        <div style={{ fontSize: "12px", color: tacticalContext.threats.length ? "var(--text)" : "var(--muted)" }}>
                          {tacticalContext.threats.length > 0
                            ? tacticalContext.threats.join(", ")
                            : "None"}
                        </div>
                      </div>

                      <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                        <span style={{ fontSize: "11px", fontWeight: 600, color: "var(--accent)" }}>
                          SAFE / FORCING MOVES ({tacticalContext.safeMoves.length})
                        </span>
                        <div style={{ display: "flex", gap: "5px", flexWrap: "wrap" }}>
                          {tacticalContext.safeMoves.slice(0, 24).map((mv) => (
                            <span
                              key={mv}
                              style={{
                                ...tagChipStyle,
                                borderColor: mv.includes("[")
                                  ? "rgba(129, 182, 76, 0.45)"
                                  : "var(--border)",
                                color: mv.includes("[") ? "var(--accent)" : "var(--text)",
                              }}
                            >
                              {mv}
                            </span>
                          ))}
                          {tacticalContext.safeMoves.length > 24 && (
                            <span style={{ fontSize: "11px", color: "var(--muted)" }}>
                              +{tacticalContext.safeMoves.length - 24} more
                            </span>
                          )}
                        </div>
                      </div>

                      {tacticalContext.riskyMoves.length > 0 && (
                        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                          <span style={{ fontSize: "11px", fontWeight: 600, color: "var(--danger)" }}>
                            RISKY / HANGING MOVES ({tacticalContext.riskyMoves.length})
                          </span>
                          <div style={{ display: "flex", gap: "5px", flexWrap: "wrap" }}>
                            {tacticalContext.riskyMoves.slice(0, 16).map((mv) => (
                              <span
                                key={mv}
                                style={{
                                  ...tagChipStyle,
                                  borderColor: "rgba(239, 68, 68, 0.35)",
                                  color: "var(--danger)",
                                }}
                              >
                                {mv}
                              </span>
                            ))}
                            {tacticalContext.riskyMoves.length > 16 && (
                              <span style={{ fontSize: "11px", color: "var(--muted)" }}>
                                +{tacticalContext.riskyMoves.length - 16} more
                              </span>
                            )}
                          </div>
                        </div>
                      )}
                    </>
                  )}

                  {stepLogs.length > 0 && (
                    <div
                      style={{
                        borderTop: "1px solid var(--border)",
                        paddingTop: "8px",
                        fontSize: "11px",
                        color: "var(--muted)",
                        display: "flex",
                        flexDirection: "column",
                        gap: "3px",
                      }}
                    >
                      {stepLogs.map((log, i) => (
                        <div key={`${log.node}-${i}`}>
                          <code style={{ color: "var(--info)" }}>{log.node}</code>:{" "}
                          {log.detail}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div
                  style={{
                    background: "var(--surface-alt)",
                    border: "1px solid var(--border)",
                    borderRadius: "8px",
                    padding: "16px",
                    display: "flex",
                    flexDirection: "column",
                    gap: "12px",
                  }}
                >
                  <div style={{ fontSize: "13px", color: "var(--muted)", lineHeight: 1.5 }}>
                    Make a move as {playerColor === "w" ? "White" : "Black"} (or switch sides
                    below the board), or click a <strong>Quick-Test Tactical Position</strong>{" "}
                    to watch the Python LangGraph pipeline and WebLLM stream live.
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                    {TACTICAL_PRESETS.map((preset) => (
                      <button
                        key={preset.name}
                        type="button"
                        onClick={() => handleLoadFen(preset.fen)}
                        style={{
                          textAlign: "left",
                          padding: "10px 12px",
                          borderRadius: "8px",
                          background: "var(--bg)",
                          border: "1px solid var(--border)",
                          color: "var(--text)",
                          cursor: "pointer",
                          display: "flex",
                          flexDirection: "column",
                          gap: "2px",
                        }}
                      >
                        <span style={{ fontSize: "13px", fontWeight: 600 }}>
                          {preset.name}
                        </span>
                        <span style={{ fontSize: "11px", color: "var(--muted)" }}>
                          {preset.description}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                gap: "8px",
                overflow: "hidden",
              }}
            >
              <div style={{ display: "flex", justifyContent: "flex-end" }}>
                <button
                  type="button"
                  onClick={handleCopyPgn}
                  style={iconButtonStyle}
                  disabled={game.history().length === 0}
                >
                  <Copy size={13} />
                  {copiedPgn ? "Copied PGN!" : "Copy PGN"}
                </button>
              </div>
              <div
                ref={moveHistoryRef}
                style={{
                  flex: 1,
                  overflowY: "auto",
                  background: "var(--bg)",
                  border: "1px solid var(--border)",
                  borderRadius: "8px",
                  padding: "8px",
                  fontSize: "13px",
                }}
              >
                {movePairs.length === 0 ? (
                  <div style={{ color: "var(--muted)", padding: "8px" }}>
                    No moves played yet.
                  </div>
                ) : (
                  movePairs.map((pair) => (
                    <div
                      key={pair.num}
                      style={{
                        display: "grid",
                        gridTemplateColumns: "36px 1fr 1fr",
                        padding: "4px 8px",
                        borderRadius: "4px",
                      }}
                    >
                      <span style={{ color: "var(--muted)" }}>{pair.num}.</span>
                      <span style={{ fontWeight: 500 }}>{pair.white}</span>
                      <span style={{ fontWeight: 500 }}>{pair.black ?? ""}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

function PlayerBar({
  name,
  isAi,
  active,
  thinking,
  captured,
  advantage,
}: {
  name: string;
  isAi: boolean;
  active: boolean;
  thinking: boolean;
  captured: string[];
  advantage: number;
}) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        padding: "8px 12px",
        borderRadius: "8px",
        background: "var(--surface)",
        border: `1px solid ${active ? "var(--accent)" : "var(--border)"}`,
        boxShadow: active ? "0 0 0 1px rgba(129, 182, 76, 0.25)" : "none",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
        <div
          style={{
            width: "26px",
            height: "26px",
            borderRadius: "6px",
            background: "var(--surface-alt)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            border: "1px solid var(--border)",
          }}
        >
          {isAi ? <Bot size={15} color="var(--accent)" /> : <User size={15} />}
        </div>
        <span style={{ fontSize: "13px", fontWeight: 600 }}>{name}</span>
        {thinking && <Loader2 size={13} className="spin" color="var(--accent)" />}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
        {captured.length > 0 && (
          <span style={{ fontSize: "14px", letterSpacing: "1px", opacity: 0.9 }}>
            {captured.join("")}
          </span>
        )}
        {advantage > 0 && (
          <span
            style={{
              fontSize: "11px",
              fontWeight: 700,
              padding: "1px 6px",
              borderRadius: "4px",
              background: "var(--surface-alt)",
              color: "var(--muted)",
            }}
          >
            +{advantage}
          </span>
        )}
      </div>
    </div>
  );
}

const iconButtonStyle: React.CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  gap: "5px",
  padding: "6px 10px",
  borderRadius: "7px",
  border: "1px solid var(--border)",
  background: "var(--surface-alt)",
  color: "var(--text)",
  fontSize: "12px",
  fontWeight: 500,
  cursor: "pointer",
};

const tabButtonStyle: React.CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  gap: "6px",
  padding: "6px 12px",
  borderRadius: "7px",
  border: "1px solid transparent",
  fontSize: "12px",
  fontWeight: 600,
  cursor: "pointer",
};

const tagChipStyle: React.CSSProperties = {
  fontSize: "11px",
  fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
  padding: "2px 7px",
  borderRadius: "6px",
  background: "var(--bg)",
  border: "1px solid var(--border)",
  color: "var(--text)",
};

const overlayBackdropStyle: React.CSSProperties = {
  position: "absolute",
  inset: 0,
  background: "rgba(0, 0, 0, 0.65)",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  zIndex: 20,
  borderRadius: "4px",
};

const modalCardStyle: React.CSSProperties = {
  background: "var(--surface)",
  border: "1px solid var(--border)",
  borderRadius: "10px",
  padding: "18px 20px",
  textAlign: "center",
  boxShadow: "0 16px 40px rgba(0, 0, 0, 0.55)",
};

export default App;
