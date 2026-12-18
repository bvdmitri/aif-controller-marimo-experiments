"""Anonymous usage log for the deployed notebooks.

On the public server every notebook session writes one line when it opens and
two lines per run (start, and finish or failure), so the server logs show
whether and how the notebooks are used::

    [usage] 2026-12-14 12:41:30Z open 04_benchmark_controllers s=3fa9c1 Firefox/macOS NL
    [usage] 2026-12-14 12:41:52Z run  04_benchmark_controllers s=3fa9c1 benchmark ctrls=fixed_time,perfect_info,aif days=90 seed=42
    [usage] 2026-12-14 12:43:24Z done 04_benchmark_controllers s=3fa9c1 benchmark 92s

A visitor is identified only by a random tag per browser session, the browser
and OS family, and the country code if the proxy in front of the server sends
one (Cloudflare's ``cf-ipcountry``). No IP address is recorded.

The lines go to the process's real stderr (``docker compose logs``). When
``AIF_USAGE_DIR`` is set they are also appended as JSON lines to
``$AIF_USAGE_DIR/usage-YYYY-MM.jsonl``, which survives container rebuilds;
``scripts/usage_summary.py`` summarises those files.

Logging is active only on the deployed server (:func:`notebook_io.is_deployed`)
and never raises: a failure to log must not break a notebook.

Usage in a notebook::

    usage = usage_log("04_benchmark_controllers")   # logs "open"
    ...
    with usage.run("benchmark", ctrls=list(specs), days=90, seed=42):
        ...                                          # logs "run", then "done"/"fail"
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from aif_traffic.notebook_io import is_deployed

USAGE_DIR_ENV = "AIF_USAGE_DIR"
_LOCK = threading.Lock()


def _browser_os(user_agent: str) -> tuple[str, str]:
    """Browser and OS family from a user-agent string (coarse, no dependency)."""
    ua = user_agent or ""
    low = ua.lower()
    if not ua:
        return "unknown", "unknown"
    if any(k in low for k in ("bot", "crawl", "spider", "headless", "python",
                              "curl", "wget", "httpclient", "monitor")):
        return "bot", "bot"
    if "Edg/" in ua:
        browser = "Edge"
    elif "OPR/" in ua or "Opera" in ua:
        browser = "Opera"
    elif "Firefox/" in ua or "FxiOS" in ua:
        browser = "Firefox"
    elif "Chrome/" in ua or "CriOS" in ua or "Chromium" in ua:
        browser = "Chrome"
    elif "Safari/" in ua:
        browser = "Safari"
    else:
        browser = "other"
    if "iPhone" in ua or "iPad" in ua:
        os_name = "iOS"
    elif "Android" in ua:
        os_name = "Android"
    elif "Windows" in ua:
        os_name = "Windows"
    elif "Mac OS X" in ua or "Macintosh" in ua:
        os_name = "macOS"
    elif "Linux" in ua or "X11" in ua:
        os_name = "Linux"
    else:
        os_name = "other"
    return browser, os_name


def _client_info() -> dict:
    """Browser, OS and country of the current marimo session's request."""
    try:
        import marimo as mo

        request = mo.app_meta().request
        headers = {k.lower(): v for k, v in dict(request.headers).items()} if request else {}
    except Exception:  # noqa: BLE001 - no request outside a served session
        headers = {}
    browser, os_name = _browser_os(headers.get("user-agent", ""))
    info = {"browser": browser, "os": os_name}
    country = (headers.get("cf-ipcountry") or "").strip().upper()
    if country and country != "XX":
        info["country"] = country
    return info


def _fmt_value(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple, set, frozenset)):
        return ",".join(_fmt_value(x) for x in v)
    if isinstance(v, dict):
        return ",".join(str(k) for k in v)
    return str(v).replace(" ", "_")


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


class UsageLog:
    """Usage logger for one notebook session (create it with :func:`usage_log`)."""

    def __init__(self, notebook: str, *, enabled: bool | None = None) -> None:
        self.notebook = notebook
        self.session = secrets.token_hex(3)
        self.enabled = is_deployed() if enabled is None else enabled

    def event(self, event: str, *, action: str | None = None,
              text: str = "", **record) -> None:
        """Write one usage line (stderr) and one JSON record (if configured)."""
        if not self.enabled:
            return
        try:
            now = datetime.now(timezone.utc)
            parts = ["[usage]", now.strftime("%Y-%m-%d %H:%M:%SZ"),
                     f"{event:<4}", self.notebook, f"s={self.session}"]
            if action:
                parts.append(action)
            if text:
                parts.append(text)
            line = " ".join(parts)
            stream = sys.__stderr__ or sys.stderr
            with _LOCK:
                stream.write(line + "\n")
                stream.flush()
            out_dir = os.environ.get(USAGE_DIR_ENV, "").strip()
            if out_dir:
                rec = {"time": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
                       "event": event, "notebook": self.notebook,
                       "session": self.session}
                if action:
                    rec["action"] = action
                rec.update({k: _jsonable(v) for k, v in record.items()})
                path = Path(out_dir) / f"usage-{now:%Y-%m}.jsonl"
                data = json.dumps(rec, separators=(",", ":")) + "\n"
                with _LOCK:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # One small O_APPEND write: atomic across the server's
                    # notebook processes sharing this file.
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(data)
        except Exception:  # noqa: BLE001 - logging must never break a notebook
            pass

    def open(self) -> UsageLog:
        """Log the session opening, with the visitor's browser, OS and country."""
        if self.enabled:
            info = _client_info()
            text = f"{info['browser']}/{info['os']}"
            if "country" in info:
                text += f" {info['country']}"
            self.event("open", text=text, **info)
        return self

    @contextmanager
    def run(self, action: str, **fields):
        """Log a run: "run" with ``fields`` on entry, then "done" with the run
        time or "fail" with the exception type (the exception is re-raised)."""
        text = " ".join(f"{k}={_fmt_value(v)}" for k, v in fields.items())
        self.event("run", action=action, text=text, settings=fields)
        t0 = time.monotonic()
        try:
            yield self
        except BaseException as exc:
            secs = round(time.monotonic() - t0)
            self.event("fail", action=action, text=f"{type(exc).__name__} {secs}s",
                       error=type(exc).__name__, seconds=secs)
            raise
        secs = round(time.monotonic() - t0)
        self.event("done", action=action, text=f"{secs}s", seconds=secs)


def usage_log(notebook: str) -> UsageLog:
    """Create the session's usage logger and log that the notebook was opened."""
    return UsageLog(notebook).open()
