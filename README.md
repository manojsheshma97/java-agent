# Java Agent

[![test](https://github.com/manojsheshma97/java-agent/actions/workflows/test.yml/badge.svg)](https://github.com/manojsheshma97/java-agent/actions/workflows/test.yml)

An AI coding agent for Java and Spring Boot projects that runs on your own computer. Point it at a project and ask it to explain code, find bugs, write tests or make changes. It can also search the official Spring Boot documentation and cite its sources.

It uses open models through [Ollama](https://ollama.com), so there are no API keys. The agent loop, tools, memory and documentation search are written from scratch, without an agent framework.

## Start

You need Python 3.9 or later and [Ollama](https://ollama.com), with Ollama running.

```bash
git clone https://github.com/manojsheshma97/java-agent.git
cd java-agent
./start.sh /path/to/your/java/project
```

The first run installs the Python packages, downloads two models (about 2.7 GB) and indexes the Spring Boot docs. Later runs start straight away.

Type `/quit` to leave, or run `./stop.sh` in another terminal. It also ends a command the agent is running in your project. Ollama stays on, because other apps may use it.

### Things to ask
```
What does OrderService do?
Find the cause of the NullPointerException in UserController.createUser
Write a JUnit test for PaymentService.processPayment
How do I expose only the health endpoint in Spring Boot?
```

| Command | What it does |
|---|---|
| `/memory` | Show what it remembers about this project |
| `/summary` | Show the detected project structure |
| `/reset` | Start a new conversation |
| `/quit` | Exit |

## How it works

```mermaid
flowchart LR
    Q[Your question] --> T[Model picks one tool]
    T --> A{Needs approval?}
    A -- no --> R[Run the tool]
    A -- yes --> U[You allow or refuse] --> R
    R --> O[Result goes back to the model]
    O --> T
    T --> F[Final answer]
```

The model repeats this for up to 15 steps, then answers. When a conversation outgrows the model's context, the oldest tool results are shortened first, and your question is always kept.

| Tool | Purpose | Asks first |
|---|---|---|
| `read_file`, `list_files` | Look around the project | No |
| `search_docs` | Search the local Spring Boot docs | No |
| `search_web` | Search DuckDuckGo | No |
| `edit_file` | Change part of a file | **Yes** |
| `write_file` | Create or replace a file | **Yes** |
| `run_build`, `run_shell` | Run Maven, Gradle or other commands | **Yes** |
| `call_api` | Send an HTTP request | **Yes** |

File tools cannot leave the project folder. If you refuse a request, the agent cannot change files or run anything else until your next question. Commands you approve run with your own permissions, so read them first. Everything stays on your computer except web searches and requests you approve.

It keeps short notes in `.agent_memory.md` inside your project. Add that file to your project's `.gitignore`, or edit it to give the agent permanent notes.

## Documentation search

`docs.py` reads the Spring Boot reference and how-to pages, splits them into passages, and stores an embedding of each one. `evaluate.py` checks whether the right page is in the top 5 passages for 36 hand-written questions:

| Search | Right page in top 5 | MRR |
|---|---|---|
| Vector (used by the agent) | 35/36 (97%) | 0.91 |
| Keyword only (BM25) | 31/36 (86%) | 0.73 |
| Hybrid (RRF) | 33/36 (92%) | 0.83 |

Hybrid search is often recommended, but here it did worse than searching by meaning alone, so the agent uses vector search. This is a small test set written by the author, so treat it as a guide, not a benchmark.

To refresh the docs, run `.venv/bin/python docs.py build`.

## Developer page
Open `docs/developer.html` in a browser for the results, the architecture and the main decisions.

![Architecture](docs/architecture.svg)

## Settings

Edit `.env`, which is created from `.env.example` on the first run.

| Setting | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `llama3.2` | Model that answers. Larger models follow the tool format more reliably |
| `EMBED_MODEL` | `mxbai-embed-large` | Model used for search. Rebuild the docs index after changing it |
| `CONTEXT_TOKENS` | `8192` | How much the model can keep in view. Higher needs more memory |
| `MAX_STEPS` | `15` | Most steps per question |
| `SHELL_TIMEOUT` | `60` | Seconds before a command is stopped |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama runs |

If every step is slow, check that no other app is using the same Ollama model with a different context size. Ollama reloads the model each time they take turns. Setting `CONTEXT_TOKENS` to the other app's value lets them share it.

## Tests

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests need neither Ollama nor a network connection.
