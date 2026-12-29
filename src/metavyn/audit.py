"""The decision log: one row per month, saying what was seen, done and why.

SQLite, because it is one file, needs no server, and any tool can open it.
Months where nothing was done are logged too; "looked, and left it alone" is a
decision a reader needs to be able to check.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .base import AdaptationResult
from .drift import DriftSignal

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    recorded_at TEXT NOT NULL,      -- when this row was written, UTC
    run TEXT NOT NULL,
    month TEXT NOT NULL,            -- the month being judged
    severity REAL NOT NULL,         -- 0 (ordinary) to 1 (most unusual)
    s_input REAL NOT NULL,          -- part from changes in the incoming numbers
    s_residual REAL NOT NULL,       -- part from this month's forecast mistakes
    s_persistent REAL NOT NULL,     -- part from mistakes that keep happening
    tier TEXT NOT NULL,             -- the repair actually carried out
    routed_tier TEXT NOT NULL,      -- the repair the router asked for
    districts TEXT NOT NULL,        -- districts the repair was trained on
    district_scores TEXT NOT NULL,  -- each district's own score as JSON, if scored
    params_updated INTEGER NOT NULL,
    seconds REAL NOT NULL,
    model_before TEXT NOT NULL,
    model_after TEXT NOT NULL,
    note TEXT NOT NULL
)
"""


class AuditLog:
    """Append-only log of a run's decisions.

    Args:
        path: SQLite file, created if missing.
        run: name of this run, so several can share a file.
        months: label per time index; the index itself is used if omitted.
    """

    def __init__(self, path: str | Path, run: str, months: list[str] | None = None):
        self.run = run
        self.months = months
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.execute(SCHEMA)
        self._db.commit()

    def record(
        self,
        signal: DriftSignal,
        routed_tier: str,
        result: AdaptationResult,
        model_before: str,
        model_after: str,
    ) -> None:
        self._db.execute(
            "INSERT INTO decisions VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                self.run,
                self.months[signal.t] if self.months else str(signal.t),
                float(signal.severity),
                float(signal.s_input),
                float(signal.s_residual),
                float(signal.s_persistent),
                result.tier,
                routed_tier,
                ", ".join(result.districts),
                json.dumps({d: round(s, 3) for d, s in (signal.district_severity or {}).items()}),
                result.n_params_updated,
                result.wall_seconds,
                model_before,
                model_after,
                result.note,
            ),
        )
        # Committed row by row: a run that crashes still leaves its history.
        self._db.commit()

    def rows(self) -> list[dict]:
        """This run's decisions, oldest first."""
        found = self._db.execute("SELECT * FROM decisions WHERE run = ? ORDER BY id", (self.run,))
        return [dict(r) for r in found]

    def close(self) -> None:
        self._db.close()
