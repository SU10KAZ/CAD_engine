"""Actual recognition substage events; no timer-generated progress."""
from contextlib import contextmanager
from contextvars import ContextVar

_callback=ContextVar('recognition_progress',default=None)

@contextmanager
def report_to(callback):
    token=_callback.set(callback)
    try:yield
    finally:_callback.reset(token)

def report(title,completed,total):
    callback=_callback.get()
    if callback:callback(title,completed,total)
