import subprocess
from typing import Optional

class OllamaError(RuntimeError):
    pass

def run_ollama(prompt: str, model: str = "mistral:instruct", timeout: Optional[int] = None) -> str:
    """
    Calls: `ollama run <model>` with the prompt on stdin.
    Requires Ollama installed and the model pulled.
    """
    try:
        proc = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode("utf-8"),
            capture_output=True,
            timeout=timeout
        )
    except FileNotFoundError as e:
        raise OllamaError("Ollama not found. Install from https://ollama.com and ensure it's on PATH.") from e

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore")
        out = proc.stdout.decode("utf-8", errors="ignore")
        raise OllamaError(f"Ollama error (code {proc.returncode}). stderr:\n{err}\nstdout:\n{out}")

    return proc.stdout.decode("utf-8", errors="ignore").strip()