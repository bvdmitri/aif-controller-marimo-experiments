"""Disk cache for the notebooks' runs and animations (``outputs/run_cache/``).

A run is saved under a hash of everything that defines it (the ``Params`` and
the seeds), so the same settings load in seconds instead of simulating again:
for the same visitor, for the next visitor and after a marimo restart.
Animations are saved the same way, under a hash of the data they show.

Two folders:

* ``run_cache/pinned/`` holds the runs made with the settings a page opens
  with (its defaults). They are never removed; there are few of them, since
  each notebook offers a fixed set of settings to compare.
* ``run_cache/`` holds everything else, capped at ``AIF_RUN_CACHE_MB``
  megabytes (default :data:`DEFAULT_LIMIT_MB`). When a write takes it over the
  cap, the least recently used entries are removed first.

On the server every notebook runs in its own process and all of them share
these folders. Each write goes to a temporary file that is then renamed into
place, and an entry another process removed is simply computed again.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import pickle
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_LIMIT_MB = 1000
_LIMIT_ENV = "AIF_RUN_CACHE_MB"
_STALE_TMP_SECONDS = 3600
_MISSING = object()

# Animations are rendered one at a time per process: rendering takes seconds of
# CPU and matplotlib's pyplot state is shared between the sessions' threads.
_RENDER_LOCK = threading.Lock()


def cache_dir() -> Path:
    """``outputs/run_cache/`` of this repository, or ``AIF_RUN_CACHE_DIR``."""
    override = os.environ.get("AIF_RUN_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "outputs" / "run_cache"


def digest(key: Any) -> str:
    """Short hash of a picklable key, used in the file names."""
    return hashlib.sha256(pickle.dumps(key)).hexdigest()[:16]


def limit_bytes() -> int:
    """The cap on the unpinned entries, from ``AIF_RUN_CACHE_MB``."""
    raw = os.environ.get(_LIMIT_ENV, "").strip()
    try:
        mb = float(raw) if raw else DEFAULT_LIMIT_MB
    except ValueError:
        mb = DEFAULT_LIMIT_MB
    return int(max(mb, 0.0) * 1e6)


def _paths(name: str, key: Any) -> tuple[Path, Path]:
    file = f"{name}_{digest(key)}.pkl"
    return cache_dir() / file, cache_dir() / "pinned" / file


def _load(path: Path) -> Any:
    try:
        with open(path, "rb") as fh:
            value = pickle.load(fh)
    except Exception:  # missing, removed meanwhile, partial or old format
        return _MISSING
    with contextlib.suppress(OSError):
        os.utime(path)  # recently used: removed last
    return value


def _store(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".pkl")
    try:
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def evict(limit: int | None = None) -> int:
    """Remove the least recently used unpinned entries until they take at most
    ``limit`` bytes (default :func:`limit_bytes`), and temporary files left by
    interrupted writes. Pinned entries are never touched. Returns the number of
    entries removed."""
    limit = limit_bytes() if limit is None else limit
    root = cache_dir()
    now = time.time()
    entries = []
    for path in root.glob("*.pkl"):
        with contextlib.suppress(OSError):
            st = path.stat()
            entries.append((st.st_mtime, st.st_size, path))
    for path in root.glob(".tmp_*"):
        with contextlib.suppress(OSError):
            if now - path.stat().st_mtime > _STALE_TMP_SECONDS:
                path.unlink()
    total = sum(size for _, size, _ in entries)
    removed = 0
    for _, size, path in sorted(entries):
        if total <= limit:
            break
        with contextlib.suppress(OSError):
            path.unlink()
            removed += 1
        total -= size
    return removed


def cached_run(name: str, key: Any, compute: Callable[[], Any], *,
               pin: bool = False) -> Any:
    """Return ``compute()``, saved to disk so the same settings never run twice.

    ``key`` is anything picklable that fully describes the run (the ``Params``
    and the seeds). ``pin=True`` (a run with the page's default settings, see
    :func:`same_as_on_open`) keeps the result for good; otherwise it is one of
    the capped, least-recently-used entries."""
    plain, pinned = _paths(name, key)
    for path in (pinned, plain):
        value = _load(path)
        if value is not _MISSING:
            if pin and path == plain:
                with contextlib.suppress(OSError):
                    pinned.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(plain, pinned)
            return value
    value = compute()
    _store(pinned if pin else plain, value)
    if not pin:
        evict()
    return value


def same_as_on_open(memo: dict, name: str, settings: Any) -> bool:
    """Whether ``settings`` equal those of the first call for ``name`` in this
    session.

    A notebook's cells first run when the page opens, with every control at its
    default, so calling this from a run cell before it checks its Run button
    tells whether a run uses the default settings. ``memo`` is a dict created
    once per session, in the notebook's first cell."""
    d = digest(settings)
    return memo.setdefault(name, d) == d


def _content_digest(obj: Any) -> str:
    """Hash of ``obj`` by content: data frames by their values, containers
    element by element, anything else by its pickle. Equal contents give the
    same hash whichever objects hold them (a pickle of a whole structure is
    not canonical: it records which equal objects are shared)."""
    import pandas as pd

    h = hashlib.sha256()
    if isinstance(obj, pd.DataFrame):
        h.update(b"frame")
        h.update(pickle.dumps(tuple(map(str, obj.columns)), protocol=4))
        h.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
    elif isinstance(obj, dict):
        h.update(b"dict")
        for k, v in obj.items():
            h.update(_content_digest(k).encode())
            h.update(_content_digest(v).encode())
    elif isinstance(obj, (list, tuple)):
        h.update(type(obj).__name__.encode())
        for v in obj:
            h.update(_content_digest(v).encode())
    else:
        h.update(pickle.dumps(obj, protocol=4))
    return h.hexdigest()


def cached_gif(name: str, inputs: Any, render: Callable[[Path], Any], *,
               pin: bool = False) -> bytes:
    """The GIF that ``render(out_path)`` writes, as bytes, saved like a run.

    ``inputs`` must determine the animation completely: the data frames it shows
    (hashed by content) and the plain values that change it (the selection,
    the figure size...). Each render writes to its own temporary file, so
    visitors never overwrite each other's animation. ``pin`` keeps it for good,
    as for the default runs it shows."""
    key = _content_digest(inputs)

    def compute() -> bytes:
        with _RENDER_LOCK:
            # Another session may have rendered it while this one waited.
            for path in _paths("gif_" + name, key):
                value = _load(path)
                if value is not _MISSING:
                    return value
            with _spinner(), tempfile.TemporaryDirectory() as tmp:
                out = Path(render(Path(tmp) / f"{name}.gif"))
                return out.read_bytes()

    return cached_run("gif_" + name, key, compute, pin=pin)


def _spinner():
    try:
        import marimo as mo

        if mo.running_in_notebook():
            return mo.status.spinner(title="Rendering the animation",
                                     subtitle="a few seconds, once per setting")
    except Exception:  # noqa: BLE001 - the spinner is cosmetic
        pass
    return contextlib.nullcontext()
