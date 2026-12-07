"""Public deterministic evaluation, local history and reporting API."""
from .runner import EvaluationRunner
from .schemas import EvaluationCase, EvaluationReport, EvaluationResult
from .dataset import Case, CorpusFile, Dataset, Page, load_dataset
from .engine import Evaluator, Prediction, score, retrieval_metrics
from .adapters import RAGAdapter, ToolAdapter, AgentAdapter, ProposalAdapter, GenerationAdapter
from .history import EvaluationHistory, compare_runs
from .reporting import markdown, write_reports, write_comparison

__all__=['EvaluationRunner','EvaluationCase','EvaluationReport','EvaluationResult','Case','CorpusFile','Dataset','Page','load_dataset','Evaluator','Prediction','score','retrieval_metrics',
         'RAGAdapter','ToolAdapter','AgentAdapter','ProposalAdapter','GenerationAdapter','EvaluationHistory','compare_runs','markdown','write_reports','write_comparison']
