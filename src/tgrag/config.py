"""Configuration from environment variables (.env is loaded if present)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path | None = None) -> None:
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


TG_HOST = env("TG_HOST", "http://127.0.0.1")
TG_RESTPP_PORT = env("TG_RESTPP_PORT", "9000")
TG_GS_PORT = env("TG_GS_PORT", "14240")
TG_USERNAME = env("TG_USERNAME", "tigergraph")
TG_PASSWORD = env("TG_PASSWORD", "tigergraph")
TG_GRAPH = env("TG_GRAPH", "AgenticR2")

LLM_PROVIDER = env("LLM_PROVIDER", "groq")
LLM_MODEL = env("LLM_MODEL", "qwen/qwen3.8-27b")
LLM_THINKING_BUDGET = int(env("LLM_THINKING_BUDGET", "0"))
# Groq reasoning models (gpt-oss): effort level and extra completion budget for reasoning tokens
LLM_REASONING_EFFORT = env("LLM_REASONING_EFFORT", "low")
LLM_REASONING_TOKENS = int(env("LLM_REASONING_TOKENS", "1500"))
# evidence shown to the answer step (characters): per tool result, and all results together.
# 16000 keeps a prompt under the Groq free tier's per-request limit; larger budgets suit paid tiers.
RESULT_CHARS = int(env("RESULT_CHARS", "9000"))
EVIDENCE_CHARS = int(env("EVIDENCE_CHARS", "16000"))
# USD per 1M tokens, used only for the cost figure in metrics.json
PRICE_IN = float(env("LLM_PRICE_IN_PER_M", "0.80"))
PRICE_OUT = float(env("LLM_PRICE_OUT_PER_M", "4.00"))

ARTIFACTS = ROOT / "artifacts"
LOGS = ROOT / "logs"
BUILD_DIR = ARTIFACTS / "build"
