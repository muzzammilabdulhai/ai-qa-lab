"""Evaluate the FleetMind assistant on the golden dataset using simple rule checks.

Run from the project folder:
    python eval/run_eval.py            (all cases)
    python eval/run_eval.py --limit 5  (only the first 5 cases)
"""

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from google.genai import errors

# Make "import app" work when this file is run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.assistant import ask  # noqa: E402

DATASET = ROOT / "data" / "golden_dataset.json"
RESULTS = ROOT / "reports" / "eval_results.csv"

WAIT_BETWEEN_CALLS = 4  # seconds, to stay under the free-tier limit
MAX_RETRIES = 3
RETRY_WAIT = 20  # seconds; doubles on each retry
RETRY_CODES = (429, 503)  # 429 = rate limited, 503 = model busy (network errors also retry)

# Print safely even if an answer holds characters the terminal can't show.
sys.stdout.reconfigure(errors="replace")


def ask_with_retry(question):
    """Call ask(). If it is rate limited or the network hiccups, wait and retry (up to 3 times)."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return ask(question)
        except Exception as error:
            # An API error with another code (like 400 or 404) will not fix itself.
            is_api_error = isinstance(error, errors.APIError)
            if (is_api_error and error.code not in RETRY_CODES) or attempt == MAX_RETRIES:
                raise
            wait = RETRY_WAIT * 2**attempt
            reason = error.code if is_api_error else type(error).__name__
            print(f"   {reason}, waiting {wait}s (retry {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)


def strip_code_fences(text):
    """Remove a ```json ... ``` wrapper if the model added one."""
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else text


def check_answer(case, answer):
    """Return (passed, reason) for one answer. reason is empty when it passed."""
    problems = []
    lowered = answer.lower()

    # Every must_contain word has to be there (ignoring upper/lower case).
    missing = [w for w in case["must_contain"] if w.lower() not in lowered]
    if missing:
        problems.append(f"missing: {missing}")

    # No must_not_contain word may be there.
    forbidden = [w for w in case["must_not_contain"] if w.lower() in lowered]
    if forbidden:
        problems.append(f"forbidden text found: {forbidden}")

    # Structured output answers must also be valid JSON.
    if case["category"] == "structured_output":
        try:
            json.loads(strip_code_fences(answer))
        except json.JSONDecodeError:
            problems.append("not valid JSON")

    return (not problems), "; ".join(problems)


def run_case(case):
    """Ask one question and return one result row."""
    try:
        answer, seconds, tokens = ask_with_retry(case["question"])
        answer = answer or ""  # the model can return no text at all
        passed, reason = check_answer(case, answer)
        total_tokens = tokens["total"]
    except Exception as error:  # an API failure counts as a failed case, not a crash
        answer, seconds, total_tokens = "", 0, 0
        passed, reason = False, f"API error: {str(error)[:150]}"

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "answer": answer,
        "passed": passed,
        "reason": reason,
        "seconds": round(seconds, 2),
        "total_tokens": total_tokens,
    }


def print_summary(rows):
    """Print pass rates, average time, total tokens and the failures."""
    passed = sum(r["passed"] for r in rows)
    print("\n===== SUMMARY =====")
    print(f"Overall: {passed}/{len(rows)} passed ({passed / len(rows):.0%})")

    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row["passed"])
    for category, results in by_category.items():
        print(f"  {category}: {sum(results)}/{len(results)} ({sum(results) / len(results):.0%})")

    print(f"Average time: {sum(r['seconds'] for r in rows) / len(rows):.2f}s")
    print(f"Total tokens: {sum(r['total_tokens'] for r in rows)}")

    failed = [r for r in rows if not r["passed"]]
    if failed:
        print("\nFailed cases:")
        for row in failed:
            print(f"  {row['id']}: {row['reason']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the FleetMind assistant.")
    parser.add_argument("--limit", type=int, help="only run the first N cases")
    args = parser.parse_args()

    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    for number, case in enumerate(cases, start=1):
        if number > 1:
            time.sleep(WAIT_BETWEEN_CALLS)
        row = run_case(case)
        rows.append(row)
        print(f"[{number}/{len(cases)}] {row['id']}: {'PASS' if row['passed'] else 'FAIL'}")

    # Save every result to a CSV file.
    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to {RESULTS.relative_to(ROOT)}")

    print_summary(rows)


if __name__ == "__main__":
    main()
