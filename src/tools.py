import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import Settings, settings

try:
    import fcntl
except ImportError:  # pragma: no cover (non-POSIX platform fallback)
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("tools")

_THREAD_LOCK = threading.Lock()


def escalate_ticket(
    query: str,
    reason: str,
    route: str = "UNKNOWN",
    max_score: float = 0.0,
    log_path: Path | None = None,
    cfg: Settings = settings,
) -> dict[str, Any]:
    """
    Creates a structured Tier-3 escalation ticket and appends it atomically
    to a JSONL log file using an in-process thread lock and an exclusive POSIX
    file lock (fcntl.flock) to prevent race conditions and line corruption.
    """
    target_path = Path(log_path) if log_path is not None else Path(cfg.ESCALATION_LOG_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    ticket: dict[str, Any] = {
        "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "query": query.strip(),
        "reason": reason.strip(),
        "route": route,
        "max_score": round(float(max_score), 4),
        "status": "ESCALATED",
    }
    serialized_line = json.dumps(ticket, ensure_ascii=False) + "\n"

    with _THREAD_LOCK:
        with open(target_path, "a", encoding="utf-8") as file_handle:
            if fcntl is not None:
                fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX)
            try:
                file_handle.write(serialized_line)
                file_handle.flush()
                os.fsync(file_handle.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)

    logger.info(
        "Escalated ticket %s (route=%s, max_score=%.4f) logged to %s.",
        ticket["ticket_id"],
        route,
        ticket["max_score"],
        target_path,
    )
    return ticket
