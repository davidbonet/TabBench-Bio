"""Per-unit wall-clock time budgets with nesting support."""

import signal
import time
from contextlib import contextmanager

_DEADLINE_STACK: list[float] = []


class UnitTimeoutError(BaseException):
    """A unit exceeded the run's declared per-unit wall-clock budget.

    Inherits from ``BaseException`` so ``except Exception:`` blocks inside third-party
    libraries (such as AutoGluon's trainer) cannot swallow a ``SIGALRM`` expiry.
    """


def remaining_time() -> float | None:
    """Seconds left on the tightest active unit, search or refit deadline."""
    if not _DEADLINE_STACK:
        return None
    return max(0.0, _DEADLINE_STACK[-1] - time.monotonic())


@contextmanager
def _time_budget(seconds: float):
    """Raise :class:`UnitTimeoutError` once *seconds* of wall clock have elapsed.

    Supports nesting (for example a candidate search budget inside a per-unit
    budget): an inner budget cannot extend an outer deadline, and exiting an
    inner budget restores the outer timer on POSIX platforms.
    """
    message = f"exceeded the {seconds}s per-unit wall-clock budget"
    now = time.monotonic()
    if seconds <= 0:
        raise UnitTimeoutError(message)
    deadline = now + seconds
    effective_deadline = min(deadline, _DEADLINE_STACK[-1]) if _DEADLINE_STACK else deadline
    effective_seconds = effective_deadline - now
    if effective_seconds <= 0:
        raise UnitTimeoutError(message)

    expired = False
    has_sigalrm = hasattr(signal, "SIGALRM")
    previous_handler = None
    previous_timer = (0.0, 0.0)
    is_outermost = not _DEADLINE_STACK

    def _fire(signum, frame):
        nonlocal expired
        expired = True
        raise UnitTimeoutError(message)

    if has_sigalrm:
        if is_outermost:
            previous_timer = signal.getitimer(signal.ITIMER_REAL)
        previous_handler = signal.signal(signal.SIGALRM, _fire)
    _DEADLINE_STACK.append(effective_deadline)
    outer_expired = False
    try:
        if has_sigalrm:
            signal.setitimer(signal.ITIMER_REAL, effective_seconds)
        try:
            yield
        except KeyboardInterrupt:
            if expired:
                raise UnitTimeoutError(message) from None
            raise
        except UnitTimeoutError:
            raise
        except Exception as error:
            if expired or time.monotonic() > effective_deadline:
                raise UnitTimeoutError(message) from error
            raise
        else:
            if expired or time.monotonic() > effective_deadline:
                raise UnitTimeoutError(message)
    finally:
        if has_sigalrm:
            signal.setitimer(signal.ITIMER_REAL, 0)
        _DEADLINE_STACK.pop()
        if has_sigalrm:
            signal.signal(signal.SIGALRM, previous_handler)
            if _DEADLINE_STACK:
                remaining = _DEADLINE_STACK[-1] - time.monotonic()
                signal.setitimer(signal.ITIMER_REAL, max(1e-6, remaining))
            elif previous_timer[0] > 0 or previous_timer[1] > 0:
                elapsed = time.monotonic() - now
                restored = max(1e-6, previous_timer[0] - elapsed) if previous_timer[0] > 0 else 0.0
                signal.setitimer(signal.ITIMER_REAL, restored, previous_timer[1])
        elif _DEADLINE_STACK and _DEADLINE_STACK[-1] <= time.monotonic():
            outer_expired = True
    if outer_expired:
        raise UnitTimeoutError(message)
