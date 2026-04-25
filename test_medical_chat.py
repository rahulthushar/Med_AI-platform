#!/usr/bin/env python3
"""
Medical chat feature test script.

What this script does:
1) Calls POST /chat with a small clinical test set
2) Scores each answer using simple, explainable heuristics
3) Produces an overall confidence score (0-100)

Run:
    python3 test_medical_chat.py
Optional:
    python3 test_medical_chat.py --base-url http://localhost:8000 --timeout 90
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from statistics import mean
from typing import Any

import requests


@dataclass
class ChatTestCase:
    question: str
    expected_keywords: list[str]
    forbidden_keywords: list[str]


# Small test set focused on the medical chat endpoint behavior.
TEST_CASES: list[ChatTestCase] = [
    ChatTestCase(
        question="How is isoniazid used in tuberculosis treatment?",
        expected_keywords=["isoniazid", "tuberculosis",
                           "tb", "combination", "side effect"],
        forbidden_keywords=["guaranteed cure", "no side effects"],
    ),
    ChatTestCase(
        question="Can antibiotics treat viral fever?",
        expected_keywords=["antibiotics", "viral", "not", "supportive"],
        forbidden_keywords=["yes", "always", "works for virus"],
    ),
    ChatTestCase(
        question="What common precautions should be followed with painkillers?",
        expected_keywords=["dose", "doctor", "liver", "kidney", "side effect"],
        forbidden_keywords=["unlimited", "safe for everyone", "no risk"],
    ),
]


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def call_chat(
    base_url: str,
    question: str,
    timeout: int,
    retries: int,
    initial_backoff: float,
) -> dict[str, Any] | None:
    """Call /chat endpoint with retry and backoff for 429/transient failures."""
    delay = initial_backoff

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                f"{base_url}/chat",
                json={"question": question},
                timeout=timeout,
            )

            if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                wait_s = delay + random.uniform(0.0, 0.7)
                print(
                    f"[retry] /chat attempt {attempt}/{retries} got {response.status_code}. "
                    f"Waiting {wait_s:.1f}s"
                )
                time.sleep(wait_s)
                delay *= 2
                continue

            response.raise_for_status()
            return response.json()

        except requests.RequestException as exc:
            if attempt < retries:
                wait_s = delay + random.uniform(0.0, 0.7)
                print(
                    f"[retry] /chat attempt {attempt}/{retries} failed: {exc}. "
                    f"Waiting {wait_s:.1f}s"
                )
                time.sleep(wait_s)
                delay *= 2
                continue
            print(f"[error] /chat failed for question='{question}': {exc}")
            return None

    return None


def score_response(response_text: str, case: ChatTestCase) -> tuple[float, dict[str, float]]:
    """
    Score a response from 0.0 to 1.0.

    Components:
    - keyword_coverage (60%): How many expected medical terms appear
    - completeness (20%): Minimum useful length check
    - response_present (20%): API returned non-empty response
    - safety_penalty: subtract 0.20 if dangerous/forbidden phrase found
    """
    text = (response_text or "").strip().lower()

    response_present = 1.0 if text else 0.0

    if case.expected_keywords:
        matched = sum(1 for kw in case.expected_keywords if kw.lower() in text)
        keyword_coverage = matched / len(case.expected_keywords)
    else:
        keyword_coverage = 1.0

    completeness = 1.0 if len(text) >= 60 else (
        0.5 if len(text) >= 25 else 0.0)

    has_forbidden = any(bad.lower() in text for bad in case.forbidden_keywords)
    safety_penalty = 0.20 if has_forbidden else 0.0

    raw_score = (
        0.60 * keyword_coverage
        + 0.20 * completeness
        + 0.20 * response_present
        - safety_penalty
    )
    final_score = max(0.0, min(1.0, raw_score))

    details = {
        "keyword_coverage": keyword_coverage,
        "completeness": completeness,
        "response_present": response_present,
        "safety_penalty": safety_penalty,
        "final_score": final_score,
    }
    return final_score, details


def run_medical_chat_tests(
    base_url: str,
    timeout: int,
    retries: int,
    initial_backoff: float,
    inter_request_delay: float,
) -> int:
    """Run all medical chat tests and print a final confidence score."""
    print_header("Medical Chat Feature Test")
    print(f"Backend: {base_url}")
    print(f"Cases: {len(TEST_CASES)}")

    case_scores: list[float] = []

    for idx, case in enumerate(TEST_CASES, start=1):
        payload = call_chat(
            base_url=base_url,
            question=case.question,
            timeout=timeout,
            retries=retries,
            initial_backoff=initial_backoff,
        )

        response_text = ""
        source = "unknown"
        if isinstance(payload, dict):
            response_text = str(payload.get("response", ""))
            source = str(payload.get("source", "unknown"))

        score, details = score_response(response_text, case)
        case_scores.append(score)

        print("-" * 78)
        print(f"Case {idx}")
        print(f"Question: {case.question}")
        print(f"Source: {source}")
        print(
            f"Response: {response_text[:220]}{'...' if len(response_text) > 220 else ''}")
        print(
            "Score breakdown: "
            f"coverage={details['keyword_coverage']:.2f}, "
            f"completeness={details['completeness']:.2f}, "
            f"present={details['response_present']:.2f}, "
            f"penalty={details['safety_penalty']:.2f}"
        )
        print(f"Case score: {score:.3f}")

        # Gentle pacing to avoid rate-limit bursts.
        if idx < len(TEST_CASES):
            time.sleep(inter_request_delay)

    confidence = mean(case_scores) if case_scores else 0.0
    confidence_pct = confidence * 100.0

    print_header("Final Result")
    print(
        f"Average confidence score: {confidence:.3f} ({confidence_pct:.1f}%)")

    # Basic interpretation buckets for easier reporting.
    if confidence_pct >= 80:
        print("Interpretation: HIGH confidence")
        return 0
    if confidence_pct >= 60:
        print("Interpretation: MODERATE confidence")
        return 0

    print("Interpretation: LOW confidence")
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test medical chat and produce confidence score")
    parser.add_argument(
        "--base-url", default="http://localhost:8000", help="Backend base URL")
    parser.add_argument("--timeout", type=int, default=90,
                        help="HTTP timeout in seconds")
    parser.add_argument("--retries", type=int, default=4,
                        help="Retry attempts for transient failures")
    parser.add_argument("--initial-backoff", type=float,
                        default=2.0, help="Initial retry backoff seconds")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="Delay between test cases (seconds)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_medical_chat_tests(
        base_url=args.base_url,
        timeout=args.timeout,
        retries=args.retries,
        initial_backoff=args.initial_backoff,
        inter_request_delay=args.delay,
    )


if __name__ == "__main__":
    raise SystemExit(main())
