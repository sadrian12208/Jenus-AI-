"""
Jenus AI — Code Engine
Handles reading, writing, and executing code files.
Supports Python, JavaScript, HTML, CSS, and more.
"""

import subprocess
import os
import sys
from pathlib import Path


# Supported language extensions
LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".md": "markdown",
    ".txt": "text",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "csharp",
    ".rb": "ruby",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".sql": "sql",
    ".sh": "bash",
    ".bat": "batch",
    ".ps1": "powershell",
    ".xml": "xml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".env": "env",
    ".jsx": "jsx",
    ".tsx": "tsx",
    ".vue": "vue",
    ".scss": "scss",
    ".sass": "sass",
    ".less": "less",
}


def detect_language(filepath: str) -> str:
    """Detect programming language from file extension."""
    ext = Path(filepath).suffix.lower()
    return LANGUAGE_MAP.get(ext, "text")


def read_code(filepath: str) -> dict:
    """
    Read a code file and return its contents with metadata.

    Returns:
        {
            "success": bool,
            "content": str,
            "language": str,
            "filepath": str,
            "lines": int,
            "size": str,
            "error": str (if failed)
        }
    """
    try:
        path = Path(filepath).resolve()

        if not path.exists():
            return {
                "success": False,
                "content": "",
                "language": "text",
                "filepath": str(path),
                "lines": 0,
                "size": "0 B",
                "error": f"File not found: {path}",
            }

        if not path.is_file():
            return {
                "success": False,
                "content": "",
                "language": "text",
                "filepath": str(path),
                "lines": 0,
                "size": "0 B",
                "error": f"Not a file: {path}",
            }

        # Check file size (limit to 1MB for safety)
        size_bytes = path.stat().st_size
        if size_bytes > 1_048_576:
            return {
                "success": False,
                "content": "",
                "language": detect_language(str(path)),
                "filepath": str(path),
                "lines": 0,
                "size": f"{size_bytes / 1024:.1f} KB",
                "error": "File too large (>1MB). Consider reading a specific section.",
            }

        content = path.read_text(encoding="utf-8", errors="replace")
        language = detect_language(str(path))
        lines = content.count("\n") + 1

        # Human-readable size
        if size_bytes < 1024:
            size_str = f"{size_bytes} B"
        else:
            size_str = f"{size_bytes / 1024:.1f} KB"

        return {
            "success": True,
            "content": content,
            "language": language,
            "filepath": str(path),
            "lines": lines,
            "size": size_str,
        }
    except Exception as e:
        return {
            "success": False,
            "content": "",
            "language": "text",
            "filepath": filepath,
            "lines": 0,
            "size": "0 B",
            "error": str(e),
        }


def write_code(filepath: str, content: str, create_dirs: bool = True) -> dict:
    """
    Write content to a file.

    Returns:
        {"success": bool, "filepath": str, "message": str}
    """
    try:
        path = Path(filepath).resolve()

        if create_dirs:
            path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(content, encoding="utf-8")

        return {
            "success": True,
            "filepath": str(path),
            "message": f"Successfully wrote {len(content)} chars to {path.name}",
        }
    except Exception as e:
        return {
            "success": False,
            "filepath": filepath,
            "message": f"Error writing file: {e}",
        }


def execute_python(code: str, timeout: int = 30) -> dict:
    """
    Execute Python code in a subprocess.

    Returns:
        {"success": bool, "stdout": str, "stderr": str, "return_code": int}
    """
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.getcwd(),
        )

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout} seconds.",
            "return_code": -1,
        }
    except Exception as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": str(e),
            "return_code": -1,
        }


def execute_file(filepath: str, timeout: int = 30) -> dict:
    """
    Execute a Python script file.

    Returns:
        {"success": bool, "stdout": str, "stderr": str, "return_code": int}
    """
    path = Path(filepath).resolve()
    if not path.exists():
        return {
            "success": False,
            "stdout": "",
            "stderr": f"File not found: {path}",
            "return_code": -1,
        }

    try:
        result = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(path.parent),
        )

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout} seconds.",
            "return_code": -1,
        }
    except Exception as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": str(e),
            "return_code": -1,
        }


def run_command(command: str, timeout: int = 30) -> dict:
    """
    Run a shell command.

    Returns:
        {"success": bool, "stdout": str, "stderr": str, "return_code": int}
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.getcwd(),
        )

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Command timed out after {timeout} seconds.",
            "return_code": -1,
        }
    except Exception as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": str(e),
            "return_code": -1,
        }
