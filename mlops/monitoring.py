"""Structured JSONL prediction logging and in-memory MLOps metrics (Part E).

Implements all three observability metric types:
1. Counter: ``total_predictions`` and ``total_errors`` (plus per-endpoint counts).
2. Gauge: ``recent_cancel_flag_rate`` (share of last 100 cancel-risk predictions flagged).
3. Latency distribution: rolling request latencies in milliseconds (P50 / P95 / P99).

Privacy invariant:
    Logs written to ``logs/predictions.jsonl`` contain ONLY timestamp,
    model_version, endpoint, prediction, confidence, and latency_ms — never
    raw request bodies, customer/order identifiers, PII, or credentials.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List

import numpy as np

DEFAULT_LOG_PATH = Path("logs") / "predictions.jsonl"


class ServiceMonitor:
    """Thread-safe counter, gauge, and latency tracker with JSONL logging."""

    def __init__(self, log_path: Path | str = DEFAULT_LOG_PATH) -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self.endpoint_counts: Dict[str, int] = {}
        self._cancel_flags_window: Deque[int] = deque(maxlen=100)
        self._latencies_ms: List[float] = []

    def reset(self) -> None:
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self.endpoint_counts.clear()
            self._cancel_flags_window.clear()
            self._latencies_ms.clear()

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_prediction(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: float,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> Dict[str, Any]:
        """Update counters/gauge/latency and append one structured JSONL line."""
        entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": str(model_version),
            "endpoint": str(endpoint),
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 3),
        }

        with self._lock:
            self.total_predictions += 1
            self.endpoint_counts[endpoint] = self.endpoint_counts.get(endpoint, 0) + 1
            self._latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self._cancel_flags_window.append(int(cancel_flag))

            os.makedirs(self.log_path.parent, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        return entry

    def recent_cancel_flag_rate(self) -> float:
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        with self._lock:
            if not self._cancel_flags_window:
                return 0.0
            return float(sum(self._cancel_flags_window) / len(self._cancel_flags_window))

    def latency_summary(self) -> Dict[str, float]:
        """Return count, mean, P50, P95, and P99 latencies in milliseconds."""
        with self._lock:
            arr = np.asarray(self._latencies_ms, dtype=np.float64)
        if len(arr) == 0:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        return {
            "count": int(len(arr)),
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "endpoint_counts": dict(self.endpoint_counts),
            "recent_cancel_flag_rate_last_100": round(self.recent_cancel_flag_rate(), 4),
            "latency": self.latency_summary(),
        }


# Shared singleton used by app/main.py
monitor = ServiceMonitor(DEFAULT_LOG_PATH)
