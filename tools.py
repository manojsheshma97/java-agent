"""
tools.py — All agent tools: file I/O, shell, documentation and web search, HTTP API.
Each tool returns a plain string observation the agent reads back.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable, Optional

import requests
from duckduckgo_search import DDGS
from loguru import logger

from docs import DocsIndex, format_results
from java_utils import detect_build_command

SHELL_TIMEOUT = int(os.getenv("SHELL_TIMEOUT", "60"))
MAX_RESULT_CHARS = 6000  # longest tool result sent to the model

# These can change files, run code or send data out, so the user approves each call.
NEEDS_APPROVAL = {"write_file", "edit_file", "run_shell", "run_build", "call_api"}

# Asks the user about one call: (tool name, args) -> allowed?
Approver = Callable[[str, dict], bool]


# ── Tool registry (shown to the LLM in system prompt) ────────────────────────

TOOL_REGISTRY: dict[str, dict] = {
    "read_file": {
        "description": "Read a file. Path must be relative to the project root, e.g. 'src/main/java/com/example/Foo.java' or 'pom.xml'.",
        "args": {
            "path": "file path relative to project root (string)",
            "start_line": "first line to read, for long files (number, default 1)",
        },
    },
    "edit_file": {
        "description": "Change part of an existing file by replacing text. Prefer this over write_file for existing files.",
        "args": {
            "path": "relative file path (string)",
            "old_text": "exact text to replace; must appear once in the file (string)",
            "new_text": "replacement text (string)",
        },
    },
    "write_file": {
        "description": "Create a new file, or replace a whole file. Creates parent directories if needed.",
        "args": {"path": "relative file path (string)", "content": "full file content (string)"},
    },
    "list_files": {
        "description": "List files in a directory tree. Paths are relative to the project root. Use 'src/main/java' to browse source, '.' for root.",
        "args": {
            "directory": "directory path relative to project root, e.g. 'src/main/java' or '.' (string, default '.')",
            "extension": "file extension filter e.g. '.java' — omit to list all files (string, optional)",
        },
    },
    "run_shell": {
        "description": (
            "Run a shell command in the project root. Use for grep, find, git, etc. "
            "Avoid destructive commands."
        ),
        "args": {"command": "shell command (string)"},
    },
    "run_build": {
        "description": (
            "Run Maven or Gradle (auto-detected). Pass goals/tasks like "
            "'test', 'compile', 'clean install', 'test -Dtest=MyTest'."
        ),
        "args": {"args": "Maven goals or Gradle tasks (string)"},
    },
    "search_docs": {
        "description": (
            "Search the official Spring Boot documentation (stored locally). Prefer this over "
            "search_web for Spring Boot questions, and cite the Source links you used."
        ),
        "args": {"query": "search query (string)"},
    },
    "search_web": {
        "description": (
            "Search the web for Java/Spring Boot solutions, error messages, or documentation. "
            "Returns top result snippets."
        ),
        "args": {"query": "search query (string)"},
    },
    "call_api": {
        "description": "Make an HTTP request to an external REST API.",
        "args": {
            "url": "full URL (string)",
            "method": "HTTP method: GET POST PUT DELETE (string, default GET)",
            "headers": "request headers as JSON object (optional)",
            "body": "request body as JSON object for POST/PUT (optional)",
        },
    },
}


def tools_schema_text() -> str:
    lines = []
    for name, spec in TOOL_REGISTRY.items():
        lines.append(f'  "{name}": {spec["description"]}')
        for arg, desc in spec["args"].items():
            lines.append(f'    - {arg}: {desc}')
    return "\n".join(lines)


# ── Tool implementations ──────────────────────────────────────────────────────

class ToolExecutor:
    def __init__(self, project_root: Path, approve: Optional[Approver] = None) -> None:
        self.root = project_root.resolve()
        self.approve = approve or (lambda tool, args: False)  # deny unless someone can be asked
        self.denied = False  # reset at the start of each question
        self._docs: Optional[DocsIndex] = None

    def _safe_path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if path != self.root and self.root not in path.parents:
            raise PermissionError(f"Path escapes project root: {relative}")
        return path

    # ── read_file ─────────────────────────────────────────────────────────────

    def read_file(self, path: str, start_line: int = 1) -> str:
        try:
            target = self._safe_path(path)
            if not target.exists():
                return f"ERROR: File not found: {path}"
            if target.stat().st_size > 500_000:
                return f"ERROR: File too large (>{500_000} bytes). Use run_shell with grep/head instead."
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(int(start_line or 1), 1)
            shown, size = [], 0
            for line in lines[start - 1:]:
                size += len(line) + 1
                if shown and size > MAX_RESULT_CHARS - 200:
                    break
                shown.append(line)
            following = start + len(shown)
            text = "\n".join(shown)
            if following <= len(lines):
                text += f"\n[Lines {start}-{following - 1} of {len(lines)}. Use start_line={following} for more.]"
            return text or "(empty)"
        except PermissionError as e:
            return f"ERROR: {e}"
        except Exception as e:
            return f"ERROR reading {path}: {e}"

    # ── write_file ────────────────────────────────────────────────────────────

    def write_file(self, path: str, content: str) -> str:
        try:
            target = self._safe_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"OK: Written {len(content)} chars to {path}"
        except PermissionError as e:
            return f"ERROR: {e}"
        except Exception as e:
            return f"ERROR writing {path}: {e}"

    # ── edit_file ─────────────────────────────────────────────────────────────

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        try:
            target = self._safe_path(path)
            if not target.is_file():
                return f"ERROR: File not found: {path}"
            # Bytes, so line endings and unusual characters elsewhere stay untouched
            before = target.read_bytes()
            old, new = old_text.encode(), new_text.encode()
            count = before.count(old) if old else 0
            if count != 1:
                return f"ERROR: old_text appears {count} times in {path}; it must appear exactly once. Read the file and copy the text exactly."
            target.write_bytes(before.replace(old, new))
            return f"OK: Edited {path}"
        except Exception as e:
            return f"ERROR editing {path}: {e}"

    # ── list_files ────────────────────────────────────────────────────────────

    def list_files(self, directory: str = ".", extension: Optional[str] = None) -> str:
        try:
            target = self._safe_path(directory)
            if not target.is_dir():
                return f"ERROR: Not a directory: {directory}"
            pattern = f"**/*{extension}" if extension else "**/*"
            files = sorted(
                p.relative_to(self.root)
                for p in target.glob(pattern)
                if p.is_file() and ".git" not in p.parts
            )
            if not files:
                return "No files found."
            # Cap at 100 results
            display = files[:100]
            suffix = f"\n… and {len(files) - 100} more" if len(files) > 100 else ""
            return "\n".join(str(f) for f in display) + suffix
        except Exception as e:
            return f"ERROR: {e}"

    # ── run_shell ─────────────────────────────────────────────────────────────

    def run_shell(self, command: str) -> str:
        try:
            logger.info(f"$ {command}")
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=SHELL_TIMEOUT,
            )
            out = result.stdout.strip()
            err = result.stderr.strip()
            combined = []
            if out:
                combined.append(out)
            if err:
                combined.append(f"STDERR:\n{err}")
            if result.returncode != 0:
                combined.append(f"Exit code: {result.returncode}")
            return "\n".join(combined) if combined else "(no output)"
        except subprocess.TimeoutExpired:
            return f"ERROR: Command timed out after {SHELL_TIMEOUT}s"
        except Exception as e:
            return f"ERROR: {e}"

    # ── run_build ─────────────────────────────────────────────────────────────

    def run_build(self, args: str) -> str:
        cmd = detect_build_command(self.root)
        return self.run_shell(f"{cmd} {args}")

    # ── search_docs ───────────────────────────────────────────────────────────

    def search_docs(self, query: str) -> str:
        try:
            if self._docs is None:
                self._docs = DocsIndex.load()
            return format_results(self._docs.search(query)) or "No results found."
        except Exception as e:
            return f"ERROR searching docs: {e}"

    # ── search_web ────────────────────────────────────────────────────────────

    def search_web(self, query: str) -> str:
        # Always append Java context if not already present
        if "java" not in query.lower() and "spring" not in query.lower():
            query = f"Java {query}"
        try:
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=5):
                    results.append(
                        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n"
                    )
            return "\n---\n".join(results) if results else "No results found."
        except Exception as e:
            return f"ERROR searching web: {e}"

    # ── call_api ──────────────────────────────────────────────────────────────

    def call_api(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict] = None,
        body: Optional[dict] = None,
    ) -> str:
        try:
            resp = requests.request(
                method.upper(),
                url,
                headers=headers or {},
                json=body,
                timeout=(5, 30),
            )
            content = resp.text[:3000]
            return f"Status: {resp.status_code}\nBody:\n{content}"
        except Exception as e:
            return f"ERROR: {e}"

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def execute(self, tool_name: str, args: dict) -> str:
        dispatch = {
            "read_file": lambda a: self.read_file(a.get("path", ""), a.get("start_line", 1)),
            "edit_file": lambda a: self.edit_file(a.get("path", ""), a.get("old_text", ""), a.get("new_text", "")),
            "write_file": lambda a: self.write_file(a.get("path", ""), a.get("content", "")),
            "list_files": lambda a: self.list_files(a.get("directory", "."), a.get("extension")),
            "run_shell": lambda a: self.run_shell(a.get("command", "")),
            "run_build": lambda a: self.run_build(a.get("args", "compile")),
            "search_docs": lambda a: self.search_docs(a.get("query", "")),
            "search_web": lambda a: self.search_web(a.get("query", "")),
            "call_api": lambda a: self.call_api(
                a.get("url", ""),
                a.get("method", "GET"),
                a.get("headers"),
                a.get("body"),
            ),
        }
        fn = dispatch.get(tool_name)
        if fn is None:
            return f"ERROR: Unknown tool '{tool_name}'. Available: {', '.join(dispatch)}"
        if tool_name in NEEDS_APPROVAL:
            # One "no" covers the whole question, so the model cannot reach the same result with another tool
            if self.denied or not self.approve(tool_name, args):
                self.denied = True
                return (f"DENIED: the user did not allow {tool_name}. Nothing was changed. Tools that need approval "
                        "are off until the next question. Tell the user what you wanted to do and why.")
        result = fn(args)
        if len(result) > MAX_RESULT_CHARS:
            # Keep both ends: build errors are usually summarised last
            half = MAX_RESULT_CHARS // 2
            result = f"{result[:half]}\n[… {len(result) - 2 * half} characters left out …]\n{result[-half:]}"
        return result
