"""Instrumented TigerGraph client.

Every installed-query call made while answering a question goes through
``TigerGraphClient.run``. It records a UTC start/end timestamp, the query name,
its parameters, the row count and the wall-clock time, and appends the record to
the TigerGraph query log (``logs/tigergraph_query_log.jsonl``). The same record
is returned to the agent, which copies it into the answer's trace, so every
``tigergraph: true`` trace step has a matching, timestamped log line
(joined on ``call_id``).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from urllib.parse import quote, urlencode

from .. import config

_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class TigerGraphError(RuntimeError):
    pass


class TigerGraphUnavailable(RuntimeError):
    """The server could not be reached at all (not a query error): the caller must not answer."""


class TigerGraphClient:
    def __init__(self, log_path: Path | None = None, run_id: str = "adhoc"):
        self.base = f"{config.TG_HOST}:{config.TG_RESTPP_PORT}"
        self.gs_base = f"{config.TG_HOST}:{config.TG_GS_PORT}"
        self.graph = config.TG_GRAPH
        self.log_path = log_path or (config.LOGS / "tigergraph_query_log.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.context: dict[str, Any] = {}
        self._token: str | None = None
        self.session = requests.Session()

    # ------------------------------------------------------------ auth
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def _refresh_token(self) -> None:
        r = self.session.post(f"{self.gs_base}/gsql/v1/tokens", auth=(config.TG_USERNAME, config.TG_PASSWORD),
                              json={"graph": self.graph}, timeout=30)
        if r.ok:
            self._token = r.json().get("token")

    # ------------------------------------------------------------ queries
    def run(self, query: str, params: dict | None = None, step: int | None = None) -> tuple[list, dict]:
        """Run an installed query. Returns (results, log_record)."""
        params = params or {}
        call_id = uuid.uuid4().hex[:12]
        ts_start = utc_now()
        t0 = time.perf_counter()
        url = f"{self.base}/query/{self.graph}/{query}"
        qs = urlencode(_query_string(params), quote_via=quote)  # spaces as %20, not "+"
        try:
            r = self.session.get(url, params=qs, headers=self._headers(), timeout=120)
            if r.status_code in (401, 403) and not self._token:
                self._refresh_token()
                r = self.session.get(url, params=qs, headers=self._headers(), timeout=120)
        except requests.RequestException as exc:
            raise TigerGraphUnavailable(f"{query}: TigerGraph unreachable ({type(exc).__name__})") from exc
        if r.status_code in (502, 503, 504):
            raise TigerGraphUnavailable(f"{query}: TigerGraph unavailable (HTTP {r.status_code})")
        ms = int(round((time.perf_counter() - t0) * 1000))
        ts_end = utc_now()
        try:
            body = r.json()
        except ValueError:
            body = {"error": True, "message": r.text[:500]}
        results = body.get("results") or []
        err = bool(body.get("error")) or not r.ok
        rows = count_rows(results)
        rec = {
            "call_id": call_id, "run_id": self.run_id, **self.context, "step": step,
            "ts_start": ts_start, "ts_end": ts_end, "endpoint": f"GET /query/{self.graph}/{query}",
            "query": query, "params": params, "rows": rows, "ms": ms, "http_status": r.status_code,
            "error": (body.get("message") or "")[:300] if err else "",
        }
        with _LOCK, open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if err:
            raise TigerGraphError(f"{query}: {rec['error'] or r.status_code}")
        return results, rec

    def ping(self) -> bool:
        try:
            r = self.session.get(f"{self.base}/echo", headers=self._headers(), timeout=10)
            if r.status_code in (401, 403):
                self._refresh_token()
                r = self.session.get(f"{self.base}/echo", headers=self._headers(), timeout=10)
            return r.ok
        except requests.RequestException:
            return False


def _query_string(params: dict) -> list[tuple[str, str]]:
    """RESTPP query-string encoding: SET/LIST params repeat the key; bools are true/false."""
    out: list[tuple[str, str]] = []
    for k, v in params.items():
        if isinstance(v, (list, tuple, set)):
            out.extend((k, str(x)) for x in v)
        elif isinstance(v, bool):
            out.append((k, "true" if v else "false"))
        else:
            out.append((k, str(v)))
    return out


def count_rows(results: list) -> int:
    """Rows = sum of list lengths / map sizes in the PRINT blocks (scalars count once)."""
    n = 0
    for block in results:
        if not isinstance(block, dict):
            n += 1
            continue
        for v in block.values():
            if isinstance(v, list):
                n += len(v)
            elif isinstance(v, dict):
                n += len(v)
            else:
                n += 0
    return n
