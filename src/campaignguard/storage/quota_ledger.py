"""Crash-safe atomic persistent quota ledger across generation, retries, repairs, and evaluation."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class QuotaExceededError(RuntimeError):
    pass


class PersistentQuotaLedger:
    """Coordinates shared provider call budgets via exclusive O_CREAT|O_EXCL locks and monotonic non-rollback."""

    def __init__(self, ledger_path: Path, usable_limit: int = 450, hard_limit: int = 500) -> None:
        self.ledger_path = Path(ledger_path)
        self.lock_path = self.ledger_path.with_suffix(".lock")
        self.usable_limit = usable_limit
        self.hard_limit = hard_limit
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_path.exists():
            self._write_atomic({"attempted_calls": 0, "succeeded_calls": 0, "failed_calls": 0, "usable_limit": usable_limit})

    @contextlib.contextmanager
    def _locked(self, timeout_sec: float = 10.0) -> Iterator[None]:
        deadline = time.monotonic() + timeout_sec
        fd = None
        while time.monotonic() < deadline:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode("ascii"))
                os.close(fd)
                fd = None
                break
            except FileExistsError:
                # Reap stale lock older than 30s
                try:
                    if time.time() - self.lock_path.stat().st_mtime > 30.0:
                        self.lock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                time.sleep(0.02)
        else:
            raise TimeoutError(f"Timed out acquiring quota lock: {self.lock_path}")
        try:
            yield
        finally:
            self.lock_path.unlink(missing_ok=True)

    def _read_state(self) -> dict[str, Any]:
        return json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def _write_atomic(self, data: dict[str, Any]) -> None:
        tmp = self.ledger_path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, self.ledger_path)
                return
            except PermissionError:
                time.sleep(0.02)
        os.replace(tmp, self.ledger_path)

    def reserve_call(self, purpose: str = "inference") -> dict[str, Any]:
        with self._locked():
            st = self._read_state()
            att = int(st.get("attempted_calls", 0))
            if att >= self.usable_limit:
                raise QuotaExceededError(f"Quota usable_limit reached ({att}/{self.usable_limit}) for {purpose}")
            st["attempted_calls"] = att + 1
            self._write_atomic(st)
            return dict(st)

    def record_outcome(self, success: bool) -> dict[str, Any]:
        with self._locked():
            st = self._read_state()
            k = "succeeded_calls" if success else "failed_calls"
            st[k] = int(st.get(k, 0)) + 1
            self._write_atomic(st)
            return dict(st)
