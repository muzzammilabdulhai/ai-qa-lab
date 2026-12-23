"""Evaluate the FleetMind assistant on the golden dataset using simple rule checks.

Run from the project folder:
    python eval/run_eval.py                    (all cases, rule checks only)
    python eval/run_eval.py --limit 5          (only the first 5 cases)
    python eval/run_eval.py --judge            (also grade answers with the LLM judge)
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
from eval.judge import SCORES, judge  # noqa: E402

DATASET = ROOT / "data" / "golden_dataset.json"
RESULTS = ROOT / "reports" / "eval_results.csv"

WAIT_BETWEEN_CALLS = 4  # seconds, to stay under the free-tier limit
MAX_RETRIES = 3
RETRY_WAIT = 20  # seconds; doubles on each retry
RETRY_CODES = (429, 503)  # 429 = rate limited, 503 = model busy (network errors also retry)
PASS_SCORE = 4  # with --judge, every score must be at least this

# Print safely even if an answer holds characters the terminal can't show.
sys.stdout.reconfigure(errors="replace")

last_call_time = 0.0


def call_api(function, *args):
    """Call the API function with a 4-second gap after the previous call, retrying on errors."""
    global last_call_time
    for attempt in range(MAX_RETRIES + 1):
        # Wait until WAIT_BETWEEN_CALLS seconds have passed since the last call.
        time.sleep(max(0, last_call_time + WAIT_BETWEEN_CALLS - time.monotonic()))
        try:
            return function(*args)
        except Exception as error:
            # An API error with another code (like 400 or 404) will not fix itself.
            is_api_error = isinstance(error, errors.APIError)
            if (is_api_error and error.code not in RETRY_CODES) or attempt == MAX_RETRIES:
                raise
            wait = RETRY_WAIT * 2**attempt
            reason = error.code if is_api_error else type(error).__name__
            print(f"   {reason}, waiting {wait}s (retry {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
        finally:
            last_call_time = time.monotonic()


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


def judge_answer(case, answer):
    """Grade the answer with the LLM judge. Returns (scores_dict_or_None, judge_reason, judge_passed)."""
    try:
        result = call_api(judge, case["question"], case["expected_behaviour"], answer)
    except Exception as error:  # a judge failure counts as a failed judgement
        return None, f"judge error: {str(error)[:150]}", False
    judge_passed = all(result[name] >= PASS_SCORE for name in SCORES)
    return result, result["reason"], judge_passed


def run_case(case, use_judge):
    """Ask one question (and optionally judge the answer). Returns one result row."""
    scores, judge_reason, judge_passed = None, "", None  # None = not judged
    try:
        answer, seconds, tokens = call_api(ask, case["question"])
        answer = answer or ""  # the model can return no text at all
        passed, reason = check_answer(case, answer)
        total_tokens = tokens["total"]
        if use_judge:
            scores, judge_reason, judge_passed = judge_answer(case, answer)
    except Exception as error:  # an API failure counts as a failed case, not a crash
        answer, seconds, total_tokens = "", 0, 0
        passed, reason = False, f"API error: {str(error)[:150]}"

    # With --judge, the judge must also be happy for the case to pass.
    if judge_passed is False:
        low = {n: scores[n] for n in SCORES if scores and scores[n] < PASS_SCORE}
        reason = "; ".join(filter(None, [reason, f"judge failed: {low or judge_reason}"]))
    row = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "answer": answer,
        "passed": passed and judge_passed is not False,
        "reason": reason,
        "seconds": round(seconds, 2),
        "total_tokens": total_tokens,
    }
    for name in SCORES:
        row[name] = scores[name] if scores else ""
    row["judge_reason"] = judge_reason
    row["judge_passed"] = "" if judge_passed is None else judge_passed
    return row


def print_summary(rows, use_judge):
    """Print pass rates, average time, total tokens and the failures."""
    passed = sum(r["passed"] for r in rows)
    print("\n===== SUMMARY =====")
    print(f"Overall: {passed}/{len(rows)} passed ({passed / len(rows):.0%})")

    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    for category, group in by_category.items():
        ok = sum(r["passed"] for r in group)
        print(f"  {category}: {ok}/{len(group)} ({ok / len(group):.0%})")

    print(f"Average time: {sum(r['seconds'] for r in rows) / len(rows):.2f}s")
    print(f"Total tokens: {sum(r['total_tokens'] for r in rows)}")

    failed = [r for r in rows if not r["passed"]]
    if failed:
        print("\nFailed cases:")
        for row in failed:
            print(f"  {row['id']}: {row['reason']}")

    if use_judge:
        print("\nAverage judge scores per category:")
        for category, group in by_category.items():
            judged = [r for r in group if r["correctness"] != ""]
            if judged:
                averages = ", ".join(
                    f"{name} {sum(r[name] for r in judged) / len(judged):.1f}" for name in SCORES
                )
                print(f"  {category}: {averages}")
        judge_failed = [r for r in rows if r["judge_passed"] is False]
        print("\nCases the judge failed:" if judge_failed else "\nThe judge failed no cases.")
        for row in judge_failed:
            scores = ", ".join(f"{n}={row[n]}" for n in SCORES) if row["correctness"] != "" else "no scores"
            print(f"  {row['id']}: {scores} | {row['judge_reason']}")


def save_csv(rows):
    """Save every result to a CSV file. If the file is locked (open in Excel), use a new name."""
    RESULTS.parent.mkdir(exist_ok=True)
    path = RESULTS
    try:
        file = open(path, "w", newline="", encoding="utf-8")
    except PermissionError:
        path = RESULTS.with_name(f"eval_results_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        print(f"\n{RESULTS.name} is locked (open in another program), saving to {path.name} instead.")
        file = open(path, "w", newline="", encoding="utf-8")
    with file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description="Evaluate the FleetMind assistant.")
    parser.add_argument("--limit", type=int, help="only run the first N cases")
    parser.add_argument("--judge", action="store_true", help="also grade answers with the LLM judge")
    args = parser.parse_args()

    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    for number, case in enumerate(cases, start=1):
        row = run_case(case, args.judge)
        rows.append(row)
        print(f"[{number}/{len(cases)}] {row['id']}: {'PASS' if row['passed'] else 'FAIL'}")

    saved_to = save_csv(rows)
    print(f"\nSaved results to {saved_to.relative_to(ROOT)}")

    print_summary(rows, args.judge)


if __name__ == "__main__":
    main()
