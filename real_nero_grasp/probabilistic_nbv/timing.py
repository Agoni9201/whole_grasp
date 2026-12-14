"""Monotonic wall timers for NBV diagnostics; never estimate past timings."""

from contextlib import contextmanager
from datetime import datetime, timezone
from time import perf_counter


class StepTimings:
    """Record exclusive phases or individual calls in one clock domain.

    Separate recorders describe nested scopes. Their totals must not be added
    to a parent's total. Call timers also retain time spent in rejected checks.
    """

    def __init__(self):
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self._started = perf_counter()
        self._finished = None
        self._active = None
        self._steps = []

    def _append(self, name, start, end, metadata):
        self._steps.append(dict(
            step=name, seconds=end - start,
            start_offset_s=start - self._started,
            end_offset_s=end - self._started, **metadata,
        ))

    def phase(self, name, **metadata):
        now = perf_counter()
        if self._active is not None:
            previous, start, details = self._active
            self._append(previous, start, now, details)
        self._active = name, now, metadata

    @contextmanager
    def measure(self, name, **metadata):
        start = perf_counter()
        try:
            yield
        except BaseException as error:
            metadata = dict(metadata, error_type=type(error).__name__)
            raise
        finally:
            self._append(name, start, perf_counter(), metadata)

    def finish(self):
        if self._finished is None:
            self._finished = perf_counter()
            if self._active is not None:
                name, start, metadata = self._active
                self._append(name, start, self._finished, metadata)
                self._active = None
        return self.report()

    def report(self):
        totals = {}
        for row in self._steps:
            totals[row["step"]] = totals.get(row["step"], 0.0) + row["seconds"]
        return dict(
            started_utc=self.started_utc,
            total_seconds=(perf_counter() if self._finished is None else self._finished) - self._started,
            measured_seconds=sum(totals.values()), seconds_by_step=totals,
            steps=[dict(row) for row in self._steps],
        )
