import sys
import logging
from olii.benchmarks.swe_bench_pro import SWEBenchProRunner

logger = logging.getLogger(__name__)

class RegressionGuard:
    """Automatic regression validation engine.

    Ensures that any improvements to future targets (like GAIA) never
    cause performance drops on previously mastered benchmarks (like SWE-bench Pro).
    """

    def __init__(self, target_benchmark: str = "SWE-bench Pro", baseline_score: float = 100.0):
        self.target_benchmark = target_benchmark
        self.baseline_score = baseline_score
        self.runner = SWEBenchProRunner()

    def run_validation(self, limit: int = 2) -> bool:
        """Executes SWE-bench Pro validation suite and asserts no regression."""
        logger.info(f"Triggering Anti-Regression validation check against {self.target_benchmark}...")

        result = self.runner.run_eval_suite(limit=limit)
        current_score = result["average_score"]

        logger.info(f"Baseline Score: {self.baseline_score}% | Current Score: {current_score}%")

        if current_score < self.baseline_score:
            logger.error("!!! REGRESSION ALERT !!!")
            logger.error(f"Score for {self.target_benchmark} dropped from {self.baseline_score}% to {current_score}%.")
            logger.error("Wiping out past benchmark gains is prohibited. Rolling back changes is mandatory.")
            raise ValueError(f"REGRESSION DETECTED on {self.target_benchmark}: Baseline {self.baseline_score}% -> Current {current_score}%")

        logger.info(f"SUCCESS: Zero regressions detected on {self.target_benchmark}.")
        return True

if __name__ == "__main__":
    guard = RegressionGuard()
    try:
        guard.run_validation()
        sys.exit(0)
    except Exception as e:
        print(f"Error during validation: {e}", file=sys.stderr)
        sys.exit(1)
