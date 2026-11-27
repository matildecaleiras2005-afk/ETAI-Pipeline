import os
from src.evaluate import corrected_paired_test

def save_test_result(results_dir: str, comparison_name: str, result: dict) -> None:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "statistical_tests.txt")

    report = (
        f"Anomalies Treatment Comparison: {comparison_name}\n"
        f"Mean Difference: {result['mean_diff']:.4f}\n"
        f"Wins: {result['wins']}\n"
        f"t-statistic: {result['t']:.4f}\n"
        f"p-value: {result['p_value']:.4f}\n"
        + "-" * 40
        + "\n"
    )

    with open(path, "a", encoding="utf-8") as f:
        f.write(report)
    print(f"\n[Saved] Result appended to {path}")


scores_none = [0.715, 0.705, 0.729, 0.730, 0.735]
scores_isolation_forest = [0.719, 0.699, 0.726, 0.728, 0.731]
scores_lof = [0.719, 0.699, 0.732, 0.727, 0.730]


n_splits = 5
test_train_ratio = 1.0 / (n_splits - 1)

comparisons = [
    ("None vs Isolation Forest", scores_none, scores_isolation_forest),
    ("None vs LOF", scores_none, scores_lof),
    ("Isolation Forest vs LOF", scores_isolation_forest, scores_lof),
]

for label, scores_a, scores_b in comparisons:
    result = corrected_paired_test(scores_a, scores_b, test_train_ratio)

    print(f"\n--- Corrected Paired t-Test: {label} ---")
    print(f"Mean Difference: {result['mean_diff']:.4f}")
    print(f"Wins: {result['wins']}")
    print(f"t-statistic: {result['t']:.4f}")
    print(f"p-value: {result['p_value']:.4f}")

    save_test_result("results", f"GradientBoosting - {label}", result)