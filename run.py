"""
Single-command launcher for both the Python FastAPI/LangGraph backend
and the Vite React frontend.

Usage:
    python run.py
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"


def get_venv_python() -> str:
    if os.name == "nt":
        candidate = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    else:
        candidate = ROOT_DIR / ".venv" / "bin" / "python"
    return str(candidate) if candidate.exists() else sys.executable


def main() -> int:
    python_exe = get_venv_python()
    npm_exe = shutil.which("npm") or ("npm.cmd" if os.name == "nt" else "npm")

    print(f"[run.py] Using Python: {python_exe}")
    print("[run.py] Starting FastAPI + LangGraph backend on http://localhost:8000 ...")
    backend_proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "main:app", "--reload", "--port", "8000"],
        cwd=str(BACKEND_DIR),
    )

    print("[run.py] Starting Vite frontend on http://localhost:5173 ...")
    frontend_proc = subprocess.Popen(
        [npm_exe, "run", "dev"],
        cwd=str(FRONTEND_DIR),
        shell=(os.name == "nt"),
    )

    procs = [backend_proc, frontend_proc]

    try:
        while True:
            for proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"[run.py] Process exited with code {code}. Shutting down...")
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[run.py] Stopping backend and frontend...")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
