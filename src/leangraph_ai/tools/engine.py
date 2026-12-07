"""Bounded, explicit function calling. Registered Python handlers are trusted code."""
from dataclasses import dataclass
import json
import math
import re
from threading import RLock
from time import perf_counter
from typing import Callable

from leangraph_ai.exceptions import LeanGraphAIError


class ToolError(LeanGraphAIError):
    pass


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', value):
        raise ToolError('Invalid tool or argument name.')


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ToolError('Value is not finite JSON.') from exc


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ToolError('Duplicate JSON key.')
        result[key] = value
    return result


def _constant(value):
    raise ToolError('Non-finite JSON constant.')


@dataclass(frozen=True, slots=True)
class Parameter:
    name: str
    kind: str
    description: str = ''
    required: bool = True
    choices: tuple = ()
    max_length: int = 1024

    def __post_init__(self):
        _name(self.name)
        if self.kind not in ('string', 'integer', 'number', 'boolean'):
            raise ToolError('Unsupported parameter type.')
        if type(self.required) is not bool or type(self.max_length) is not int or not 1 <= self.max_length <= 8192:
            raise ToolError('Invalid parameter limits.')
        if not isinstance(self.description, str) or len(self.description) > 512 or not isinstance(self.choices, tuple) or len(self.choices) > 32:
            raise ToolError('Invalid parameter metadata.')
        for choice in self.choices:
            self.validate(choice, check_choices=False)

    def validate(self, value, *, check_choices=True):
        valid = (self.kind == 'string' and type(value) is str and 0 < len(value) <= self.max_length and bool(value.strip()) or
                 self.kind == 'integer' and type(value) is int and abs(value) <= 10**15 or
                 self.kind == 'number' and type(value) in (int, float) and abs(value) <= 10**15 and math.isfinite(value) or
                 self.kind == 'boolean' and type(value) is bool)
        if not valid or (check_choices and self.choices and value not in self.choices):
            raise ToolError(f'Invalid argument: {self.name}')

    def schema(self):
        result = {'type': self.kind, 'description': self.description}
        if self.kind == 'string':
            result.update(minLength=1, maxLength=self.max_length)
        elif self.kind in ('integer', 'number'):
            result.update(minimum=-10**15, maximum=10**15)
        if self.choices:
            result['enum'] = list(self.choices)
        return result


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: tuple[Parameter, ...]
    handler: Callable

    def __post_init__(self):
        _name(self.name)
        if not isinstance(self.description, str) or not 0 < len(self.description) <= 512 or not callable(self.handler):
            raise ToolError('Invalid tool definition.')
        if not isinstance(self.parameters, tuple) or len(self.parameters) > 16 or not all(isinstance(p, Parameter) for p in self.parameters):
            raise ToolError('Invalid parameter definitions.')
        if len({p.name for p in self.parameters}) != len(self.parameters):
            raise ToolError('Duplicate parameter.')

    def schema(self):
        return {'type': 'function', 'function': {'name': self.name, 'description': self.description,
                'parameters': {'type': 'object', 'properties': {p.name: p.schema() for p in self.parameters},
                               'required': [p.name for p in self.parameters if p.required], 'additionalProperties': False}}}

    def validate(self, args):
        if type(args) is not dict or set(args) - {p.name for p in self.parameters}:
            raise ToolError('Unexpected arguments.')
        for p in self.parameters:
            if p.name in args:
                p.validate(args[p.name])
            elif p.required:
                raise ToolError(f'Missing argument: {p.name}')


@dataclass(frozen=True, slots=True)
class ToolResult:
    name: str
    status: str
    output_json: str | None
    elapsed_ms: float
    error: str = ''

    @property
    def output(self):
        return json.loads(self.output_json) if self.output_json is not None else None


class ToolRegistry:
    def __init__(self):
        self._tools = {}
        self._lock = RLock()

    def register(self, spec):
        if not isinstance(spec, ToolSpec):
            raise ToolError('Expected ToolSpec.')
        with self._lock:
            if spec.name in self._tools or len(self._tools) >= 64:
                raise ToolError('Duplicate tool or registry limit.')
            self._tools[spec.name] = spec

    def get(self, name):
        _name(name)
        with self._lock:
            if name not in self._tools:
                raise ToolError('Unknown tool.')
            return self._tools[name]

    def schemas(self, allowed):
        for name in allowed:
            _name(name)
        return [self.get(name).schema() for name in sorted(allowed)]


class ToolSession:
    """Per-request explicit allowlist and attempted-call budget. No retries."""
    def __init__(self, registry, *, allowed, max_calls=4, max_input_bytes=8192, max_output_bytes=65536):
        if not isinstance(registry, ToolRegistry) or not isinstance(allowed, (tuple, frozenset)):
            raise ToolError('Explicit immutable allowlist required.')
        for n, cap in ((max_calls, 32), (max_input_bytes, 65536), (max_output_bytes, 1024*1024)):
            if type(n) is not int or not 1 <= n <= cap:
                raise ToolError('Invalid session limit.')
        self.registry = registry
        for name in allowed:
            _name(name)
        self.allowed = frozenset(allowed)
        self.registry.schemas(self.allowed)
        self.max_calls, self.max_input_bytes, self.max_output_bytes = max_calls, max_input_bytes, max_output_bytes
        self._calls = 0
        self._lock = RLock()

    @property
    def calls(self):
        with self._lock:
            return self._calls

    def preview_json(self, raw):
        """Validate a proposal without executing or consuming execution budget."""
        if not isinstance(raw, str) or len(raw) > self.max_input_bytes or len(raw.encode('utf-8', errors='surrogatepass')) > self.max_input_bytes:
            raise ToolError('Input budget exceeded.')
        try:
            call = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
        except (ValueError, RecursionError) as exc:
            raise ToolError('Malformed JSON call.') from exc
        if type(call) is not dict or set(call) != {'name', 'arguments'}:
            raise ToolError('Expected exactly name and arguments.')
        name = call['name']
        _name(name)
        if name not in self.allowed:
            raise ToolError('Tool not allowed.')
        self.registry.get(name).validate(call['arguments'])
        return call

    def execute_json(self, raw):
        start = perf_counter()
        with self._lock:
            if self._calls >= self.max_calls:
                raise ToolError('Call budget exhausted.')
            self._calls += 1
            call = self.preview_json(raw)
            name = call['name']
            spec = self.registry.get(name)
            try:
                output = _json(spec.handler(**call['arguments']))
                if len(output.encode('utf-8')) > self.max_output_bytes:
                    raise ToolError('Output budget exceeded.')
            except Exception:
                # Never leak exception text, local paths or partially serialized results.
                return ToolResult(name, 'error', None, (perf_counter()-start)*1000, 'Tool failed or exceeded output budget.')
            return ToolResult(name, 'ok', output, (perf_counter()-start)*1000)

    def execute(self, name, arguments):
        return self.execute_json(_json({'name': name, 'arguments': arguments}))
