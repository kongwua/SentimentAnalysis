from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


RUN_STATE_FILENAME = "_streamlit_run_state.json"


def _state_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / RUN_STATE_FILENAME


def load_run_state(output_dir: str | Path) -> dict[str, Any] | None:
    path = _state_path(output_dir)
    if not path.exists():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_run_state(output_dir: str | Path, state: dict[str, Any]) -> Path:
    path = _state_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)
    return path


def update_run_state(output_dir: str | Path, **updates: Any) -> dict[str, Any]:
    state = load_run_state(output_dir) or {}
    state.update(updates)
    save_run_state(output_dir, state)
    return state


def iso_now(now: datetime | None = None) -> str:
    return (now or datetime.now()).isoformat()


def is_run_stale(
    run_state: dict[str, Any] | None,
    *,
    now: datetime | None = None,
    stale_after_seconds: int = 20,
) -> bool:
    if not run_state:
        return False

    heartbeat_at = run_state.get("heartbeat_at")
    if not heartbeat_at:
        return False

    try:
        heartbeat_time = datetime.fromisoformat(heartbeat_at)
    except ValueError:
        return False

    current_time = now or datetime.now()
    return (current_time - heartbeat_time).total_seconds() > stale_after_seconds


def should_resume_interrupted_run(
    query: str,
    run_state: dict[str, Any] | None,
    *,
    now: datetime | None = None,
    stale_after_seconds: int = 20,
    max_retries: int = 2,
) -> dict[str, Any]:
    decision = {
        "resume": False,
        "reason": "no_previous_run",
        "next_attempt": 1,
        "next_retry_count": 0,
    }

    if not run_state:
        return decision

    if run_state.get("query") != query:
        decision["reason"] = "query_mismatch"
        return decision

    attempt = int(run_state.get("attempt", 1) or 1)
    retry_count = int(run_state.get("retry_count", 0) or 0)
    decision["next_attempt"] = attempt
    decision["next_retry_count"] = retry_count

    status = run_state.get("status", "unknown")
    if status not in {"running", "retrying"}:
        decision["reason"] = f"status_{status}"
        return decision

    if not is_run_stale(
        run_state,
        now=now,
        stale_after_seconds=stale_after_seconds,
    ):
        decision["reason"] = "run_still_active"
        return decision

    if retry_count >= max_retries:
        decision["reason"] = "retry_limit_reached"
        return decision

    decision["resume"] = True
    decision["reason"] = "stale_running_session"
    decision["next_attempt"] = attempt + 1
    decision["next_retry_count"] = retry_count + 1
    return decision
