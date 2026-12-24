#!/usr/bin/env bash
# Usage: ./start.sh /path/to/java/project
set -euo pipefail

if [ $# -ne 1 ] || [ ! -d "$1" ]; then
  echo "Usage: ./start.sh /path/to/java/project" >&2
  exit 1
fi
PROJECT="$(cd "$1" && pwd)"
cd "$(dirname "$0")"

command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com" >&2; exit 1; }
[ -f .env ] || cp .env.example .env
setting() { sed -n "s/^$1=//p" .env | tail -1; }
URL="$(setting OLLAMA_BASE_URL)"; URL="${URL:-http://localhost:11434}"

if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  echo "Installing Python packages…"
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r requirements.txt
  touch .venv/.installed
fi

curl -sf -m 5 "$URL/api/tags" >/dev/null || {
  echo "Ollama is not running. Open the Ollama app, or run: ollama serve" >&2; exit 1; }

for MODEL in "$(setting LLM_MODEL)" "$(setting EMBED_MODEL)"; do
  [ -z "$MODEL" ] || ollama show "$MODEL" >/dev/null 2>&1 || ollama pull "$MODEL"
done

[ -f docs_index/index.npz ] || {
  echo "Building the Spring Boot docs index (one time, a few minutes)…"
  .venv/bin/python docs.py build; }

exec .venv/bin/python main.py "$PROJECT"
