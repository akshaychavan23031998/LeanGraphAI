"""Opt-in local telemetry primitives."""
from .trace import TraceRecorder, Event, clean_counters

__all__ = ['TraceRecorder', 'Event', 'clean_counters']
