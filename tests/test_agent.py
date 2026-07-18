import pytest
from olii.core.agent import OliAgent
from olii.core.memory import MemoryManager
from olii.reasoning.planner import GoalPlanner
from olii.reasoning.tree_search import LanguageTreeSearch
from olii.reasoning.reflection import SelfCritique
from olii.tools.file_ops import read_file_tool, write_file_tool, patch_file_tool
from olii.tools.bash_executor import execute_bash
from olii.tools.search import search_codebase, web_search_placeholder
from olii.benchmarks.eval_runner import BenchmarkRunner
from olii.benchmarks.swe_bench_pro import SWEBenchProRunner
from olii.benchmarks.regression_guard import RegressionGuard

def test_memory_manager():
    """Tests short-term memory adding, retrieval, and summarizing/pruning."""
    mem = MemoryManager(max_context_len=2)
    mem.add_message("user", "Hello first")
    mem.add_message("assistant", "Hi there")
    assert len(mem.history) == 2

    # Prunes when limit exceeded
    mem.add_message("user", "Hello third")
    assert len(mem.history) < 3
    assert "[Compressed past interaction]" in mem.summary_prefix

def test_goal_planner():
    """Tests the breakdown of complex tasks by the GoalPlanner."""
    planner = GoalPlanner()
    checklist = planner.generate_checklist("Test code implementation")
    assert len(checklist) >= 1
    assert "task" in checklist[0]

def test_oli_agent_run():
    """Tests sequential execution and correction loop on a mockup run."""
    agent = OliAgent()
    output = agent.run("Improve agent coverage")
    assert len(output) > 0

def test_tools():
    """Tests system tools: File reading/writing/patching and bash execution."""
    filepath = "tests/test_temp_file.txt"
    write_res = write_file_tool(filepath, "initial content")
    assert "Success" in write_res

    read_res = read_file_tool(filepath)
    assert read_res == "initial content"

    patch_res = patch_file_tool(filepath, "initial", "updated")
    assert "Success" in patch_res
    assert read_file_tool(filepath) == "updated content"

    # bash execution
    res = execute_bash("echo 'hello sandbox'")
    assert res["success"] is True
    assert "hello sandbox" in res["stdout"]

    # codebase search
    search_res = search_codebase("updated", "tests")
    assert any("test_temp_file.txt" in path for path in search_res)

    # Cleanup
    execute_bash(f"rm -f {filepath}")

def test_tree_search_and_reflection():
    """Tests Monte Carlo tree search path tracing and code self-critique."""
    searcher = LanguageTreeSearch(max_depth=2, num_branches=2)
    thought = searcher.search("Optimize agent latency")
    assert len(thought) > 0

    critique = SelfCritique()
    failure_info = critique.analyze_failure("print('hello')", "SyntaxError", 1)
    assert "critique" in failure_info
    assert failure_info["needs_retry"] is True

def test_benchmark_runner(monkeypatch):
    """Tests execution of the self-correcting agent on mock benchmark tasks."""
    runner = BenchmarkRunner()

    # Clean mocking inside the test file
    def mock_agent_run(self, objective):
        if "echo 'hello'" in objective.lower():
            return "Hello"
        if "reverse" in objective.lower():
            return "cba"
        return "Deterministic response for testing"

    monkeypatch.setattr(OliAgent, "run", mock_agent_run)

    samples = [
        {"task": "Echo 'Hello'", "expected": "Hello"},
        {"task": "Reverse a string 'abc'", "expected": "cba"}
    ]
    res = runner.run_benchmark_suite("HumanEval", samples)
    assert res["success"] is True
    assert res["average_score"] >= 90.0

def test_swe_bench_pro_runner(monkeypatch):
    """Tests the SWE-bench Pro runner with test-specific monkeypatching."""
    runner = SWEBenchProRunner()

    # Clean test mock simulating successful agent execution on mock problems
    def mock_agent_run(self, objective):
        return "diff --git patched solution"

    def mock_verify_patch(self, repo, patch_content):
        return True

    monkeypatch.setattr(OliAgent, "run", mock_agent_run)
    monkeypatch.setattr(SWEBenchProRunner, "verify_patch_via_test_suite", mock_verify_patch)

    res = runner.run_eval_suite(limit=1)
    assert res["benchmark"] == "SWE-bench Pro"
    assert res["total_count"] == 1
    assert res["average_score"] == 100.0

def test_regression_guard(monkeypatch):
    """Tests the regression guard validation mechanism."""
    guard = RegressionGuard(baseline_score=100.0)

    # Clean test mock simulating zero-regression
    def mock_run_eval_suite(self, limit):
        return {"average_score": 100.0}

    monkeypatch.setattr(SWEBenchProRunner, "run_eval_suite", mock_run_eval_suite)

    assert guard.run_validation(limit=1) is True
