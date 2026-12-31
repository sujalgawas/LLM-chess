# LLM-chess

In-Browser Chess AI (**SFT V3** Qwen2.5-3B on WebGPU via `@mlc-ai/web-llm`) orchestrated by a **Python FastAPI + LangGraph** tactical-tagging backend (`python-chess`), ready for combined deployment on **Vercel**.

## Architecture
- **`frontend/`**: React + TypeScript + Vite (`react-chessboard` + `@mlc-ai/web-llm`) running `sujalgawas/chess-qwen2.5-3b-sft-v3-q4f16_1-MLC` in-browser on WebGPU.
- **`backend/`**: FastAPI + LangGraph (`langgraph`) + `python-chess` running the SFT V3 1-ply tactical tagger (`[MATE]`, `[WIN]`, `[CHK]`, `[TRADE]`, `[HANGS_*]`) and move validation/retries.
- **`api/index.py` + `vercel.json`**: Combined Vercel deployment serving `frontend/dist` and routing `/api/*` to the FastAPI Python serverless function.

## Deploy on Vercel
Import this repository in Vercel with default settings (`vercel.json` and root `requirements.txt` configure both the Vite frontend build and the Python `/api/*` backend automatically).

## Run Locally (Single Command)
```bash
python run.py
```
Open `http://localhost:5173` in Chrome/Edge 113+ with WebGPU enabled.
