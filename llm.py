"""
llm.py — Ollama LLM wrapper with JSON-mode support, retry logic, and streaming.
"""

from __future__ import annotations

import json
import os
from typing import Generator, Optional

import requests
from dotenv import load_dotenv
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("LLM_MODEL", "llama3.2")


class OllamaLLM:
    def __init__(
        self,
        model: str = MODEL,
        base_url: str = BASE_URL,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    def chat(
        self,
        messages: list[dict],
        json_mode: bool = False,
    ) -> str:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if json_mode:
            payload["format"] = "json"

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=(5, 120),
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        logger.debug(f"LLM raw response: {content[:200]}…")
        return content

    def chat_json(self, messages: list[dict]) -> dict:
        """Chat and parse JSON response, retrying on parse failure."""
        for attempt in range(3):
            raw = self.chat(messages, json_mode=True)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                # Try to extract JSON block from markdown fences
                import re
                match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
                if match:
                    try:
                        return json.loads(match.group(1))
                    except json.JSONDecodeError:
                        pass
                logger.warning(f"JSON parse failed (attempt {attempt + 1}): {raw[:200]}")
        return {"thought": "Parse error", "action": "final_answer", "args": {"answer": raw}}

    def chat_stream(self, messages: list) -> Generator[str, None, None]:
        """Stream the response token by token. Yields each content chunk as it arrives."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": self.temperature},
        }
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=(5, 120),
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token
            if chunk.get("done"):
                break

    def has_model(self) -> bool:
        resp = requests.get(f"{self.base_url}/api/tags", timeout=(3, 5))
        names = [m["name"] for m in resp.json().get("models", [])]
        return self.model in names or f"{self.model}:latest" in names

    def is_available(self) -> bool:
        try:
            requests.get(f"{self.base_url}/api/tags", timeout=(3, 5))
            return True
        except Exception:
            return False
