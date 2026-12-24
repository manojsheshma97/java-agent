"""
main.py — CLI entry point for the Java AI Agent.

Usage:
    python main.py /path/to/your/java/project
    python main.py .                          # current dir
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from loguru import logger
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.rule import Rule
from rich.text import Text

from agent import JavaAgent
from java_utils import detect_build_tool, summarise_project
from llm import MODEL, OllamaLLM

load_dotenv()

console = Console()

# ── Startup banner ────────────────────────────────────────────────────────────

def print_banner(project_root: Path, summary: str) -> None:
    console.print()
    console.print(Panel.fit(
        f"[bold cyan]Java AI Agent[/bold cyan]\n"
        f"[dim]Powered by Ollama · Local · No API keys[/dim]\n\n"
        f"[bold]Project:[/bold] {project_root}\n"
        f"{summary}",
        border_style="cyan",
    ))
    console.print()
    console.print(
        "[dim]Type your question. "
        "Commands: /quit  /memory  /summary  /reset  /help[/dim]"
    )
    console.print()


# ── Step renderer (features 1 + 2) ───────────────────────────────────────────

def make_step_renderer():
    """Return an on_step callback that prints each ReAct step live."""

    def render(step: int, thought: str, action: str, args: dict, observation: str) -> None:
        if action == "final_answer":
            # Signal the transition to answer delivery
            console.print()
            console.print(Rule("[cyan]Answer[/cyan]", style="cyan"))
            return

        console.print(f"\n[dim]─── Step {step} ───[/dim]")

        if thought:
            thought_short = thought[:140].replace("\n", " ")
            console.print(f"  [italic dim]💭  {escape(thought_short)}[/italic dim]")

        args_str = "  ".join(f"{k}=[cyan]{escape(repr(str(v)[:80]))}[/cyan]" for k, v in args.items())
        console.print(f"  🔧  [bold]{escape(str(action))}[/bold]  {args_str}")

        if observation:
            obs_short = observation.strip()[:200].replace("\n", " ")
            suffix = "…" if len(observation.strip()) > 200 else ""
            console.print(f"  [dim]📄  {escape(obs_short)}{suffix}[/dim]")

    return render


# ── Approval prompt ───────────────────────────────────────────────────────────

def ask_approval(tool: str, args: dict) -> bool:
    """Show exactly what will happen, then ask. Pressing Enter means no."""
    details = "\n".join(f"{k}: {v}" for k, v in args.items())
    console.print(Panel(Text(details), title=f"Allow {tool}?", border_style="yellow"))
    try:
        return Confirm.ask("[yellow]Allow this once?[/yellow]", default=False)
    except (KeyboardInterrupt, EOFError):
        return False


# ── Slash commands ────────────────────────────────────────────────────────────

def handle_slash(cmd: str, agent: JavaAgent, project_root: Path) -> bool:
    """Return True if the command was handled (agent should skip this input)."""
    cmd = cmd.strip().lower()

    if cmd in ("/quit", "/exit", "/q"):
        console.print("\n[dim]Goodbye.[/dim]")
        sys.exit(0)

    if cmd == "/memory":
        mem = agent.memory.load()
        if mem:
            console.print(Panel(mem, title="[cyan].agent_memory.md[/cyan]", border_style="dim"))
        else:
            console.print("[dim]No memory yet.[/dim]")
        return True

    if cmd == "/summary":
        console.print(Panel(
            summarise_project(project_root),
            title="[cyan]Project Summary[/cyan]",
            border_style="dim",
        ))
        return True

    if cmd == "/reset":
        agent.reset_history()
        console.print("[dim]Conversation history cleared. Memory file is unchanged.[/dim]")
        return True

    if cmd == "/help":
        console.print(
            "[bold]Commands:[/bold]\n"
            "  /quit    — exit\n"
            "  /memory  — show .agent_memory.md\n"
            "  /summary — show project structure\n"
            "  /reset   — clear conversation history (start fresh)\n"
            "  /help    — this message\n"
        )
        return True

    return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.remove()
    logger.add(Path(__file__).resolve().parent / "agent.log", rotation="5 MB", level="DEBUG")

    # ── Resolve project root
    if len(sys.argv) < 2:
        console.print("[red]Usage: python main.py /path/to/java/project[/red]")
        sys.exit(1)

    project_root = Path(sys.argv[1]).resolve()
    if not project_root.exists():
        console.print(f"[red]Path does not exist: {project_root}[/red]")
        sys.exit(1)

    # ── Preflight checks
    llm = OllamaLLM()
    if not llm.is_available():
        console.print("[red]Ollama is not running. Start it with: ollama serve[/red]")
        sys.exit(1)

    if not llm.has_model():
        console.print(f"[red]Model '{MODEL}' is not installed. Run: ollama pull {MODEL}[/red]")
        sys.exit(1)

    build_tool = detect_build_tool(project_root)
    if build_tool is None:
        console.print(
            f"[yellow]Warning: No pom.xml or build.gradle found in {project_root}.\n"
            "The agent will still work but build commands won't be available.[/yellow]"
        )

    summary = summarise_project(project_root)
    print_banner(project_root, summary)

    # ── Init agent and callbacks
    agent = JavaAgent(project_root, approve=ask_approval)
    render_step = make_step_renderer()

    # ── REPL
    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            handle_slash(user_input, agent, project_root)
            continue

        console.print()
        console.print("[dim]Working…[/dim]")

        try:
            answer = agent.run(user_input, on_step=render_step)
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopped.[/yellow]")
            continue
        except requests.RequestException as exc:
            console.print(f"[red]Ollama did not answer: {escape(str(exc))}[/red]")
            continue

        # render_step already printed the Answer rule when it saw final_answer
        console.print(Markdown(answer))
        console.print()


if __name__ == "__main__":
    main()
