"""Bounded, payload-free execution telemetry. No background exporter/network."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from threading import RLock
from time import perf_counter, process_time
from uuid import uuid4

OPERATIONS = frozenset({'evaluation', 'case', 'rag', 'tool', 'agent', 'proposal', 'generation'})
COUNTERS = frozenset({'embedding_calls', 'vector_queries', 'graph_searches', 'graph_expansions',
                      'graph_edges_examined', 'literal_scan_chunks', 'llm_calls', 'tokens',
                      'tool_calls', 'replans', 'planning_calls', 'planning_tokens',
                      'prompt_tokens', 'output_tokens', 'generation_time_us', 'prompt_time_us',
                      'model_load_time_us', 'model_execution_time_us'})


def clean_counters(values):
    """Only known non-negative integer counters; None means unknown, not zero."""
    if not isinstance(values, dict) or set(values) - COUNTERS:
        raise ValueError('Unknown telemetry counter.')
    if any(v is not None and (type(v) is not int or not 0 <= v <= 10**12) for v in values.values()):
        raise ValueError('Invalid telemetry counter.')
    return dict(values)


def rss_bytes():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except (ImportError, OSError):
        return None
    except Exception:  # telemetry must not expose paths or break execution
        return None


@dataclass(frozen=True, slots=True)
class Event:
    span_id: int
    parent_id: int | None
    operation: str
    status: str
    elapsed_ms: float
    cpu_ms: float
    rss_start: int | None
    rss_end: int | None
    counters: tuple


class Span:
    def __init__(self, span_id):
        self.span_id = span_id
        self.status = 'ok'
        self.counters = {}

    def record(self, counters, *, status='ok'):
        if status not in ('ok', 'error', 'failed'):
            raise ValueError('Invalid span status.')
        self.counters = clean_counters(counters)
        self.status = status


class TraceRecorder:
    """One recorder per run; explicit parent spans; bounded storage, no raw payloads.

    Timings use monotonic wall and process CPU clocks. RSS sampled at span
    boundaries only, not true peak and not external provider RAM.
    """
    def __init__(self, max_events=10000, *, sample_memory=True):
        if type(max_events) is not int or not 1 <= max_events <= 50000:
            raise ValueError('Invalid trace limit.')
        if type(sample_memory) is not bool:
            raise ValueError('Invalid memory sampling flag.')
        self.trace_id = uuid4().hex
        self._limit = max_events
        self._sample = sample_memory
        self._events = []
        self._active = set()
        self._next = 0
        self._dropped = 0
        self._lock = RLock()

    @contextmanager
    def span(self, operation, *, parent=None):
        if operation not in OPERATIONS:
            raise ValueError('Unknown operation.')
        with self._lock:
            if parent is not None and (type(parent) is not int or parent not in self._active):
                raise ValueError('Parent span must be active.')
            self._next += 1
            span_id = self._next
            self._active.add(span_id)
        span = Span(span_id)
        mem = rss_bytes() if self._sample else None
        start, cpu = perf_counter(), process_time()
        try:
            yield span
        except BaseException:
            span.status = 'error'
            raise
        finally:
            elapsed, cpu_elapsed = (perf_counter()-start)*1000, (process_time()-cpu)*1000
            end = rss_bytes() if self._sample else None
            # Revalidate even if caller mutated the public Span object.
            try:
                counters = tuple(sorted(clean_counters(span.counters).items()))
                status = span.status if span.status in ('ok','failed','error') else 'error'
            except (ValueError, TypeError):
                counters, status = (), 'error'
            event = Event(span_id, parent, operation, status, elapsed, cpu_elapsed, mem, end, counters)
            with self._lock:
                self._active.discard(span_id)
                if len(self._events) < self._limit:
                    self._events.append(event)
                else:
                    self._dropped += 1

    def snapshot(self):
        with self._lock:
            return {'trace_id': self.trace_id, 'dropped_events': self._dropped,
                    'events': [asdict(e) for e in sorted(self._events, key=lambda x: x.span_id)]}
