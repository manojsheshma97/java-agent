# java-agent: notes for AI coding agents

Local command-line agent for Java projects, with built-in search over the Spring Boot docs. Python, Ollama, no cloud services. See README.md for what it does.

## Commands
```bash
./start.sh /path/to/java/project                 # set up everything and run
./stop.sh                                        # stop it from another terminal; leaves Ollama on
.venv/bin/python -m pip install -r requirements-dev.txt    # once, for tests
.venv/bin/python -m pytest -q                    # tests: no Ollama or network needed
.venv/bin/python docs.py build                   # rebuild the docs index (network + Ollama)
.venv/bin/python evaluate.py                     # measure search quality
```

## Where things are
- `main.py`: terminal UI and approval prompts
- `agent.py`: system prompt and the think, act, observe loop
- `tools.py`: tools, their descriptions for the model, and which need approval
- `docs.py`: crawl, chunk, embed and search
- `llm.py`: Ollama client; `memory.py`: notes saved in the target project; `java_utils.py`: Maven/Gradle detection

## Rules
- A tool that writes, runs commands or sends data must be in `NEEDS_APPROVAL` in `tools.py`. Approval defaults to no.
- File tools must go through `_safe_path`, which keeps them inside the target project.
- To add a tool: add it to `TOOL_REGISTRY`, write the method, add it to `execute`, and test it.
- One refused approval blocks every tool that needs approval until the next question (`ToolExecutor.denied`). A real model used `write_file` to get around a refused `edit_file`.
- Everything sent to the model must fit `CONTEXT_TOKENS`; Ollama drops the start of longer chats without warning. Keep `MAX_RESULT_CHARS` and `fit_history` in place.
- Tests use a scripted model. After changing the prompt, tools or loop, also try a few questions with a real model on a throwaway project.
- Support Python 3.9: use `Optional[X]` and `List[X]`, not `X | None`.
- After changing search, run `evaluate.py` and update the results table in README.md. Never edit the numbers by hand.
- Index only official Spring documentation, and keep the one-second crawl delay.
- Never commit `.env`, logs or `docs_index/`.
- The Developer page (`docs/developer.html`) shows measured numbers from `evaluate.py`. Change them only by measuring again.
