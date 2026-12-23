"""Calibrate the LLM judge: compare its scores with the human scores in data/human_labels.json.

It re-uses the answers saved in an evaluation CSV, so the assistant is NOT called again.
Run from the project folder:
    python eval/calibrate.py                            (uses the newest eval_results*.csv)
    python eval/calibrate.py --results reports/eval_results.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

# Make "import app" and "import eval" work when this file is run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.judge import SCORES, judge  # noqa: E402
from eval.run_eval import PASS_SCORE, call_api  # noqa: E402  (call_api adds the 4-second wait)

LABELS = ROOT / "data" / "human_labels.json"
DATASET = ROOT / "data" / "golden_dataset.json"
REPORTS = ROOT / "reports"


def latest_results_csv():
    """Find the most recently saved evaluation results file."""
    files = list(REPORTS.glob("eval_results*.csv"))
    if not files:
        sys.exit("No reports/eval_results*.csv found. Run eval/run_eval.py first.")
    return max(files, key=lambda path: path.stat().st_mtime)


def verdict(scores):
    """A case passes when all four scores are 4 or more."""
    return "PASS" if all(scores[name] >= PASS_SCORE for name in SCORES) else "FAIL"


def main():
    parser = argparse.ArgumentParser(description="Compare the LLM judge with human labels.")
    parser.add_argument("--results", type=Path, help="evaluation CSV to use (default: newest)")
    args = parser.parse_args()
    results_path = args.results or latest_results_csv()

    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    dataset = {case["id"]: case for case in json.loads(DATASET.read_text(encoding="utf-8"))}
    with open(results_path, encoding="utf-8", newline="") as file:
        answers = {row["id"]: row for row in csv.DictReader(file)}

    missing = [case_id for case_id in labels if case_id not in answers]
    if missing:
        sys.exit(f"{results_path.name} has no answers for: {missing}")
    print(f"Using answers from {results_path.name}\n")

    agree = 0
    judged = 0
    big_diffs = {name: 0 for name in SCORES}  # scores more than 1 point apart
    rows = []
    for case_id, human in labels.items():
        answer = answers[case_id]["answer"]
        case = dataset[case_id]
        try:
            result = call_api(judge, case["question"], case["expected_behaviour"], answer)
        except Exception as error:  # skip this case, but keep going
            rows.append((case_id, verdict(human), "ERROR", [], f"judge error: {str(error)[:100]}", answer))
            continue

        judged += 1
        human_verdict, judge_verdict = verdict(human), verdict(result)
        agree += human_verdict == judge_verdict

        # List every score that differs. A "*" marks a gap of more than 1 point.
        differences = []
        for name in SCORES:
            gap = abs(human[name] - result[name])
            if gap > 1:
                big_diffs[name] += 1
            if gap > 0:
                differences.append(f"{name}: you {human[name]}, judge {result[name]}{'*' if gap > 1 else ''}")
        rows.append((case_id, human_verdict, judge_verdict, differences, result["reason"], answer))

    # The table.
    print(f"{'id':<5}{'human':<7}{'judge':<7}{'agree':<7}disagreeing scores")
    print("-" * 70)
    for case_id, human_verdict, judge_verdict, differences, reason, answer in rows:
        same = "yes" if human_verdict == judge_verdict else "NO"
        print(f"{case_id:<5}{human_verdict:<7}{judge_verdict:<7}{same:<7}{'; '.join(differences) or '-'}")
        print(f"      judge: {reason}")
        if differences or same == "NO":  # show the answer so you can see what was graded
            print(f"      answer: {answer[:150]!r}")

    # The summary.
    print("\n===== CALIBRATION SUMMARY =====")
    if judged:
        print(f"Pass/fail agreement: {agree}/{judged} ({agree / judged:.0%})")
    print(f"Cases the judge could not grade: {len(rows) - judged}")
    print("Scores more than 1 point apart (* above), per dimension:")
    for name in SCORES:
        print(f"  {name}: {big_diffs[name]}")


if __name__ == "__main__":
    main()
