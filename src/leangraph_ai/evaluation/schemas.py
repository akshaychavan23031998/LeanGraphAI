"""Schemas for deterministic RAG evaluation."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class EvaluationCase:

    case_id: str

    question: str

    expected_answer: str | None

    expected_sources: tuple[tuple[str, int], ...] = ()

    expected_route: str | None = None

    max_llm_calls: int | None = None

    accepted_answers: tuple[str, ...] = ()


@dataclass(slots=True)
class EvaluationResult:

    case_id: str

    question: str

    expected_answer: str | None

    actual_answer: str

    route: str

    answer_correct: bool

    sources_correct: bool

    route_correct: bool

    resource_correct: bool

    execution_time_ms: float

    embedding_calls: int

    vector_store_queries: int

    generative_llm_calls: int

    total_tokens: int

    @property
    def passed(self) -> bool:

        return all((
            self.answer_correct,
            self.sources_correct,
            self.route_correct,
            self.resource_correct,
        ))


@dataclass(slots=True)
class EvaluationReport:

    results: list[EvaluationResult] = field(
        default_factory=list
    )

    @property
    def total(self) -> int:

        return len(self.results)

    @property
    def passed(self) -> int:

        return sum(
            result.passed
            for result in self.results
        )

    @property
    def accuracy(self) -> float:

        if not self.total:
            return 0.0

        return self.passed / self.total

    @property
    def mean_latency_ms(self) -> float:

        if not self.total:
            return 0.0

        return sum(
            result.execution_time_ms
            for result in self.results
        ) / self.total

    @property
    def llm_calls(self) -> int:

        return sum(
            result.generative_llm_calls
            for result in self.results
        )

    @property
    def total_tokens(self) -> int:

        return sum(
            result.total_tokens
            for result in self.results
        )

    @property
    def answerable_count(self) -> int:

        return sum(
            result.expected_answer is not None
            for result in self.results
        )

    @property
    def correct_answerable_count(self) -> int:

        return sum(
            result.expected_answer is not None
            and result.answer_correct
            for result in self.results
        )

    @property
    def false_abstentions(self) -> int:

        return sum(
            result.expected_answer is not None
            and result.route == "abstain"
            for result in self.results
        )