#!/bin/bash
# Stops Java Agent, building its docs index, and any command it is running in your project.
# Only touches programs started from this folder. No files are deleted. Ollama is shared, so it stays on.
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"
family() { # a program and everything it started
  echo "$1"
  for CHILD in $(pgrep -P "$1"); do family "$CHILD"; done
}
PIDS=""
for PID in $(pgrep -f "[Pp]ython[^ ]* (-[A-Z] )*(main|docs|evaluate)\.py"); do
  DIR="$(lsof -a -p "$PID" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')"
  if [ "$DIR" = "$ROOT" ]; then PIDS="$PIDS $(family "$PID" | tr '\n' ' ')"; fi
done
[ -n "$PIDS" ] || { echo "Java Agent is not running."; exit 0; }
# Ask politely, never force.
kill $PIDS 2>/dev/null
for _ in $(seq 30); do
  kill -0 $PIDS 2>/dev/null || { echo "Java Agent is stopped."; exit 0; }
  sleep 0.5
done
echo "Still running after 15 seconds: $PIDS"
exit 1
