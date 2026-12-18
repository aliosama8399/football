"""
Langfuse Client & Tracing Helper (Phase 1)
===========================================
Traces RAG steps and logs evaluation scores to Langfuse (Cloud or self-hosted).

Supports Langfuse Python SDK v3 (start_as_current_span) and v4
(start_as_current_observation). Reads keys from the project .env:

    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...
    LANGFUSE_HOST=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com
    LANGFUSE_ENABLED=true                      # set false to turn tracing off

When keys / package are missing every helper is a silent no-op, so the app
never breaks because of tracing. Use `langfuse_status()` to see why.
"""

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_ENV_PATH = Path(__file__).parent.parent / ".env"
load_dotenv(_ENV_PATH)

_CLIENT = None
_INITIALIZED = False
_LAST_ATTEMPT_TS = 0.0
_STATUS = "not initialized"
_RETRY_COOLDOWN_S = 15.0


class _NoOpSpan:
    def update(self, *args, **kwargs):
        pass

    def score(self, *args, **kwargs):
        pass


_NOOP = _NoOpSpan()


def reset_langfuse() -> None:
    """Clear cached Langfuse state so the next call re-reads env vars and reconnects."""
    global _CLIENT, _INITIALIZED, _LAST_ATTEMPT_TS, _STATUS
    _CLIENT = None
    _INITIALIZED = False
    _LAST_ATTEMPT_TS = 0.0
    _STATUS = "not initialized"


def _candidate_hosts(primary_host: str) -> list[str]:
    eu_host = "https://cloud.langfuse.com"
    us_host = "https://us.cloud.langfuse.com"
    hosts = [primary_host]
    if primary_host == eu_host:
        hosts.append(us_host)
    elif primary_host == us_host:
        hosts.append(eu_host)
    return hosts


def get_langfuse():
    """Return an authenticated Langfuse client, or None (see langfuse_status())."""
    global _CLIENT, _INITIALIZED, _LAST_ATTEMPT_TS, _STATUS
    if _CLIENT is not None:
        return _CLIENT
    now = time.monotonic()
    if _INITIALIZED and (now - _LAST_ATTEMPT_TS) < _RETRY_COOLDOWN_S:
        return None
    _INITIALIZED = True
    _LAST_ATTEMPT_TS = now

    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        load_dotenv(_ENV_PATH, override=False)

    if os.getenv("LANGFUSE_ENABLED", "true").lower() in ("0", "false", "no"):
        _STATUS = "disabled by LANGFUSE_ENABLED=false"
        return None

    pk = (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()
    sk = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()
    if not pk or not sk:
        _STATUS = "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY missing in .env"
        return None

    primary_host = (
        os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    ).strip().rstrip("/")

    try:
        from langfuse import Langfuse, get_client
    except ImportError:
        _STATUS = "package not installed (pip install langfuse)"
        return None

    last_err = ""
    for cand_host in _candidate_hosts(primary_host):
        os.environ["LANGFUSE_HOST"] = cand_host
        os.environ["LANGFUSE_BASE_URL"] = cand_host
        try:
            try:
                client = Langfuse(public_key=pk, secret_key=sk, host=cand_host)
            except TypeError:
                client = get_client()
            if client is not None and client.auth_check():
                _CLIENT = client
                _STATUS = f"connected to {cand_host}"
                return _CLIENT
            last_err = f"auth_check failed for {cand_host} (wrong keys or region?)"
        except Exception as e:
            last_err = f"connection error to {cand_host}: {e}"

    _STATUS = last_err or f"connection error to {primary_host}"
    return None


def is_langfuse_connected() -> bool:
    """Return True when Langfuse Cloud/host authentication succeeded."""
    return get_langfuse() is not None


def langfuse_status() -> str:
    get_langfuse()
    return _STATUS


@contextmanager
def trace_step(name: str, metadata: Optional[dict] = None, input=None, as_type: str = "span", model: Optional[str] = None):
    """Open a span or generation; nested calls become child observations of the current trace."""
    client = get_langfuse()
    if client is None:
        yield _NOOP
        return

    kwargs = {"name": name, "input": input, "metadata": metadata}
    if model:
        kwargs["model"] = model

    try:
        if hasattr(client, "start_as_current_observation"):
            cm = client.start_as_current_observation(as_type=as_type, **kwargs)
        else:
            cm = client.start_as_current_span(**kwargs)
    except Exception as e:
        logger.debug("Langfuse span '%s' not created: %s", name, e)
        yield _NOOP
        return

    with cm as span:
        yield span


def current_trace_id() -> Optional[str]:
    client = get_langfuse()
    if client is None:
        return None
    try:
        return client.get_current_trace_id()
    except Exception:
        return None


def log_score(name: str, value: float, comment: Optional[str] = None, trace_id: Optional[str] = None):
    """Attach a numeric score to a trace (or to the current trace if none given)."""
    client = get_langfuse()
    if client is None:
        return
    try:
        if trace_id:
            client.create_score(name=name, value=float(value), trace_id=trace_id, comment=comment)
        else:
            client.score_current_trace(name=name, value=float(value), comment=comment)
    except Exception as e:
        logger.debug("Failed to log score '%s': %s", name, e)


def flush_traces():
    client = get_langfuse()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass
