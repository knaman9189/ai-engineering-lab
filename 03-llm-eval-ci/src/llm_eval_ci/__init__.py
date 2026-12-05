"""Prompt and model regression tests that run in CI."""
from .compare import Gate, compare, render_markdown
from .graders import HeuristicJudge, LLMJudge, run_checks
from .models import Case, CaseResult, RunResult, SuiteError, load_suite
from .providers import MockProvider, OpenAICompatibleProvider
from .runner import load_prompt, run_suite

__all__ = [
    "Case", "CaseResult", "Gate", "HeuristicJudge", "LLMJudge", "MockProvider",
    "OpenAICompatibleProvider", "RunResult", "SuiteError", "compare", "load_prompt",
    "load_suite", "render_markdown", "run_checks", "run_suite",
]
__version__ = "0.1.0"
