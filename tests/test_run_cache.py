"""The notebooks' disk cache: runs computed once, a size cap with the least
recently used entries removed first, default runs pinned, animations keyed by
the data they show."""

from __future__ import annotations

import os
import time

import pandas as pd
import pytest

from aif_traffic import run_cache as rc


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("AIF_RUN_CACHE_DIR", str(tmp_path / "run_cache"))
    monkeypatch.delenv("AIF_RUN_CACHE_MB", raising=False)


def _counter():
    calls = []

    def compute(value=b"x" * 1000):
        calls.append(1)
        return value

    return calls, compute


def _age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_same_key_computes_once():
    calls, compute = _counter()
    assert rc.cached_run("exp", ("p", 1), compute) == b"x" * 1000
    assert rc.cached_run("exp", ("p", 1), compute) == b"x" * 1000
    rc.cached_run("exp", ("p", 2), compute)
    assert len(calls) == 2


def test_cap_removes_least_recently_used_first(monkeypatch):
    monkeypatch.setenv("AIF_RUN_CACHE_MB", "1")          # 1 MB
    big = b"y" * 400_000                                  # three of them exceed it
    for i, age in ((1, 300), (2, 200)):
        rc.cached_run("exp", i, lambda: big)
        _age(rc._paths("exp", i)[0], age)
    rc.cached_run("exp", 1, lambda: pytest.fail("should load"))  # 1 is now recent
    rc.cached_run("exp", 3, lambda: big)                  # over the cap: drop 2
    assert rc._paths("exp", 1)[0].exists()
    assert not rc._paths("exp", 2)[0].exists()
    assert rc._paths("exp", 3)[0].exists()


def test_pinned_runs_are_never_removed(monkeypatch):
    monkeypatch.setenv("AIF_RUN_CACHE_MB", "0")
    rc.cached_run("exp", "default", lambda: b"d" * 10_000, pin=True)
    rc.cached_run("exp", "other", lambda: b"o" * 10_000)
    rc.evict()
    assert rc._paths("exp", "default")[1].exists()
    assert not rc._paths("exp", "other")[0].exists()
    assert rc.cached_run("exp", "default", lambda: pytest.fail("pinned")) == b"d" * 10_000


def test_pinning_moves_an_existing_entry():
    rc.cached_run("exp", "k", lambda: 42)
    plain, pinned = rc._paths("exp", "k")
    assert plain.exists() and not pinned.exists()
    assert rc.cached_run("exp", "k", lambda: pytest.fail("cached"), pin=True) == 42
    assert pinned.exists() and not plain.exists()


def test_unreadable_entry_is_computed_again():
    plain, _ = rc._paths("exp", "k")
    plain.parent.mkdir(parents=True)
    plain.write_bytes(b"not a pickle")
    assert rc.cached_run("exp", "k", lambda: 7) == 7


def test_limit_from_environment(monkeypatch):
    assert rc.limit_bytes() == rc.DEFAULT_LIMIT_MB * 1_000_000
    monkeypatch.setenv("AIF_RUN_CACHE_MB", "250")
    assert rc.limit_bytes() == 250_000_000
    monkeypatch.setenv("AIF_RUN_CACHE_MB", "lots")
    assert rc.limit_bytes() == rc.DEFAULT_LIMIT_MB * 1_000_000


def test_same_as_on_open_remembers_the_first_settings():
    memo = {}
    assert rc.same_as_on_open(memo, "exp1", ("defaults", 42))      # page load
    assert not rc.same_as_on_open(memo, "exp1", ("changed", 42))
    assert rc.same_as_on_open(memo, "exp1", ("defaults", 42))
    assert rc.same_as_on_open(memo, "exp2", ("changed", 42))       # own entry


def test_cached_gif_is_keyed_by_the_data_shown():
    frame = pd.DataFrame({"day": [0, 0, 1], "tau": [0, 5, 0], "L2": [1.0, 2.0, 3.0]})
    renders = []

    def render(out):
        renders.append(out)
        out.write_bytes(b"GIF89a" + bytes(len(renders)))
        return out

    a = rc.cached_gif("anim", ({"BL": frame}, (9.0, 3.0)), render)
    b = rc.cached_gif("anim", ({"BL": frame.copy()}, (9.0, 3.0)), render)  # same data
    changed = frame.assign(L2=[1.0, 2.0, 4.0])
    c = rc.cached_gif("anim", ({"BL": changed}, (9.0, 3.0)), render)
    assert a == b != c
    assert len(renders) == 2
    assert all(not p.exists() for p in renders)  # rendered into temporary files


def test_gif_key_does_not_depend_on_object_sharing():
    """Equal data held by shared or by separate objects gives the same key
    (a frame loaded from disk does not share its strings with another)."""
    name = "0.8x"
    shared = {name: pd.DataFrame({"day": [0]}), "1.0x": pd.DataFrame({"day": [0]})}
    separate = {"".join(["0.8", "x"]): pd.DataFrame({"day": [0]}),
                "".join(["1.0", "x"]): pd.DataFrame({"day": [0]})}
    assert rc._content_digest((shared, (9.0, 3.0), name)) == \
        rc._content_digest((separate, (9.0, 3.0), "".join(["0.8", "x"])))
