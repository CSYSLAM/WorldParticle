"""Scoped force-only row evaluation; ordinary v32 assembly is unchanged."""
from contextlib import contextmanager
from contextvars import ContextVar

_FORCE_ONLY = ContextVar('wp_vbd_force_only', default=False)


def force_only():
    return _FORCE_ONLY.get()


@contextmanager
def first_order_rows():
    token = _FORCE_ONLY.set(True)
    try:
        yield
    finally:
        _FORCE_ONLY.reset(token)
