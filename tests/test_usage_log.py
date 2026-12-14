"""Contract tests for the anonymous usage log of the served notebooks."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

from aif_traffic import usage_log as ul

FIREFOX_MAC = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14.5; rv:133.0) "
               "Gecko/20100101 Firefox/133.0")
CHROME_WIN = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
SAFARI_IOS = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) "
              "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 "
              "Safari/604.1")
EDGE_WIN = CHROME_WIN + " Edg/131.0.0.0"


@pytest.fixture
def stderr(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(sys, "__stderr__", buf)
    return buf


@pytest.fixture
def deployed(monkeypatch, tmp_path):
    monkeypatch.setenv("MARIMO_DEPLOY", "1")
    monkeypatch.setenv(ul.USAGE_DIR_ENV, str(tmp_path))
    return tmp_path


def _records(d: Path) -> list[dict]:
    (f,) = d.glob("usage-*.jsonl")
    return [json.loads(x) for x in f.read_text().splitlines()]


@pytest.mark.parametrize("ua,expected", [
    (FIREFOX_MAC, ("Firefox", "macOS")),
    (CHROME_WIN, ("Chrome", "Windows")),
    (EDGE_WIN, ("Edge", "Windows")),
    (SAFARI_IOS, ("Safari", "iOS")),
    ("Mozilla/5.0 (compatible; Googlebot/2.1)", ("bot", "bot")),
    ("curl/8.5.0", ("bot", "bot")),
    ("", ("unknown", "unknown")),
])
def test_browser_os(ua, expected):
    assert ul._browser_os(ua) == expected


def test_silent_when_not_deployed(monkeypatch, tmp_path, stderr):
    monkeypatch.delenv("MARIMO_DEPLOY", raising=False)
    monkeypatch.delenv("IWAI_DEPLOY", raising=False)
    monkeypatch.setenv(ul.USAGE_DIR_ENV, str(tmp_path))
    log = ul.usage_log("01_coordination_mechanism")
    with log.run("experiment", days=3):
        pass
    assert stderr.getvalue() == ""
    assert not list(tmp_path.iterdir())


def test_open_run_done_lines_and_records(deployed, stderr, monkeypatch):
    monkeypatch.setattr(ul, "_client_info",
                        lambda: {"browser": "Firefox", "os": "macOS", "country": "NL"})
    log = ul.usage_log("02_controller_benchmark")
    with log.run("benchmark", ctrls=["FT1", "perfect_info", "aif"], demand=1.0,
                 days=90, seed=42, noise="nominal regime"):
        pass
    lines = stderr.getvalue().splitlines()
    assert len(lines) == 3
    assert all(x.startswith("[usage] ") and x.split()[2].endswith("Z") for x in lines)
    s = f"s={log.session}"
    assert lines[0].endswith(f"open 02_controller_benchmark {s} Firefox/macOS NL")
    assert lines[1].endswith(
        f"run  02_controller_benchmark {s} benchmark ctrls=FT1,perfect_info,aif "
        "demand=1 days=90 seed=42 noise=nominal_regime")
    assert f"done 02_controller_benchmark {s} benchmark " in lines[2]
    assert lines[2].endswith("0s")

    recs = _records(deployed)
    assert [r["event"] for r in recs] == ["open", "run", "done"]
    assert {r["session"] for r in recs} == {log.session}
    assert recs[0]["country"] == "NL" and recs[0]["browser"] == "Firefox"
    assert recs[1]["settings"]["ctrls"] == ["FT1", "perfect_info", "aif"]
    assert recs[1]["action"] == "benchmark" and recs[2]["seconds"] == 0
    assert recs[0]["time"].endswith("Z")


def test_failure_is_logged_and_reraised(deployed, stderr):
    log = ul.usage_log("04_perfect_information")
    with pytest.raises(ValueError):
        with log.run("plan-search", grid=12):
            raise ValueError("boom")
    assert "fail 04_perfect_information" in stderr.getvalue()
    rec = _records(deployed)[-1]
    assert rec["event"] == "fail" and rec["error"] == "ValueError"


def test_no_request_and_broken_output_never_raise(deployed, stderr, monkeypatch):
    # Outside a served marimo session there is no request: browser "unknown".
    log = ul.usage_log("00_introduction")
    assert "unknown/unknown" in stderr.getvalue()
    # An unwritable usage directory must not break the notebook.
    monkeypatch.setenv(ul.USAGE_DIR_ENV, "/dev/null/not-a-dir")
    with log.run("experiment"):
        pass


def test_summary_script(deployed, stderr, capsys, monkeypatch):
    monkeypatch.setattr(ul, "_client_info",
                        lambda: {"browser": "Chrome", "os": "Linux", "country": "DE"})
    a = ul.usage_log("02_controller_benchmark")
    with a.run("benchmark", days=10):
        pass
    a.event("run", action="benchmark")          # started, never finished
    monkeypatch.setattr(ul, "_client_info", lambda: {"browser": "bot", "os": "bot"})
    b = ul.usage_log("00_introduction")
    with b.run("experiment"):
        pass

    path = Path(__file__).resolve().parents[1] / "scripts" / "usage_summary.py"
    spec = importlib.util.spec_from_file_location("usage_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    days = mod.summarise(mod.load([deployed]))
    (d,) = days.values()
    assert d["sessions"] == {"02_controller_benchmark": 1}
    assert d["bots"] == 1
    assert d["runs"] == {"02_controller_benchmark:benchmark": 2}
    assert d["outcome"]["done"] == 1 and d["outcome"]["abandoned"] == 1
    assert d["countries"] == {"DE": 1}

    monkeypatch.setattr(sys, "argv", ["usage_summary.py", str(deployed)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "sessions   1  runs   2" in out and "abandoned 1" in out
