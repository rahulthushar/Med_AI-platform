#!/usr/bin/env python3
"""
Test script for:
1) Agentic mode (LangChain-based /chat behavior)
2) Whisper model (/transcribe?stt_engine=whisper)

Run from project root:
    python3 test_agentic_whisper.py

Optional:
    python3 test_agentic_whisper.py --base-url http://localhost:8000 --audio-path sample.wav
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import tempfile
import time
import wave
from dataclasses import dataclass
from statistics import mean
from typing import Any

import requests


@dataclass
class TestResult:
    name: str
    passed: bool
    confidence: float
    details: dict[str, Any]


DEFAULT_BASE_URL = "http://localhost:8000"
REQUEST_TIMEOUT = 120
MAX_RETRIES = 4
INITIAL_BACKOFF = 2.0


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def post_with_retry(
    url: str,
    *,
    json: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT,
    retries: int = MAX_RETRIES,
) -> requests.Response:
    """POST helper with retry/backoff for transient server and rate-limit errors."""
    delay = INITIAL_BACKOFF
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                url, json=json, files=files, timeout=timeout)

            if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                wait_s = delay + random.uniform(0.0, 0.8)
                print(
                    f"[retry] POST {url} attempt {attempt}/{retries} got {response.status_code}. "
                    f"Retrying in {wait_s:.1f}s"
                )
                time.sleep(wait_s)
                delay *= 2
                continue

            response.raise_for_status()
            return response

        except requests.RequestException as exc:
            last_error = exc
            if attempt < retries:
                wait_s = delay + random.uniform(0.0, 0.8)
                print(
                    f"[retry] POST {url} attempt {attempt}/{retries} failed: {exc}. "
                    f"Retrying in {wait_s:.1f}s"
                )
                time.sleep(wait_s)
                delay *= 2
                continue
            break

    if last_error is None:
        raise RuntimeError("Request failed without an exception")
    raise last_error


def create_sample_wav(duration_s: float = 1.2, sample_rate: int = 16000) -> str:
    """Create a small WAV file with a synthetic tone and return file path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    path = tmp.name
    tmp.close()

    frequency_hz = 440.0
    amplitude = 0.25
    n_samples = int(duration_s * sample_rate)

    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit PCM
        wav_file.setframerate(sample_rate)

        frames = bytearray()
        for i in range(n_samples):
            value = amplitude * \
                math.sin(2.0 * math.pi * frequency_hz * i / sample_rate)
            sample = int(max(-1.0, min(1.0, value)) * 32767)
            frames.extend(struct.pack("<h", sample))

        wav_file.writeframes(bytes(frames))

    return path


def test_agentic_mode(base_url: str) -> TestResult:
    """Test agentic mode by validating /chat response source and output quality."""
    question = "How is isoniazid used in tuberculosis treatment and what precautions are important?"

    try:
        response = post_with_retry(
            f"{base_url}/chat",
            json={"question": question},
        )
        payload = response.json()
    except Exception as exc:
        return TestResult(
            name="Agentic Mode",
            passed=False,
            confidence=0.0,
            details={"error": str(exc)},
        )

    source = str(payload.get("source", ""))
    answer = str(payload.get("response", "")).strip()

    # Basic quality signals for agentic-mode output.
    source_langchain = 1.0 if source == "langchain" else 0.0
    response_present = 1.0 if len(answer) >= 30 else 0.0
    unfinished_trace = 1.0 if (
        "Action:" in answer or "Thought:" in answer) else 0.0
    clean_final = 1.0 - unfinished_trace

    confidence = (
        0.45 * source_langchain
        + 0.40 * response_present
        + 0.15 * clean_final
    )
    confidence = max(0.0, min(1.0, confidence))

    passed = source_langchain == 1.0 and response_present == 1.0

    return TestResult(
        name="Agentic Mode",
        passed=passed,
        confidence=confidence,
        details={
            "question": question,
            "source": source,
            "response_preview": answer[:200],
            "response_length": len(answer),
            "contains_action_trace": bool(unfinished_trace),
        },
    )


def test_whisper_model(base_url: str, audio_path: str | None = None) -> TestResult:
    """Test Whisper STT endpoint and validate the response structure."""
    generated_audio = False

    if audio_path is None:
        audio_path = create_sample_wav()
        generated_audio = True

    try:
        with open(audio_path, "rb") as f:
            files = {"file": ("test_audio.wav", f, "audio/wav")}
            response = post_with_retry(
                f"{base_url}/transcribe?stt_engine=whisper",
                files=files,
            )
        payload = response.json()
    except Exception as exc:
        return TestResult(
            name="Whisper Model",
            passed=False,
            confidence=0.0,
            details={"error": str(exc), "audio_path": audio_path},
        )

    engine_match = 1.0 if str(payload.get(
        "engine", "")).lower() == "whisper" else 0.0
    has_transcript_field = 1.0 if isinstance(
        payload.get("transcript"), str) else 0.0
    has_doctor_summary = 1.0 if isinstance(
        payload.get("doctor_summary"), str) else 0.0
    has_patient_summary = 1.0 if isinstance(
        payload.get("patient_summary"), str) else 0.0

    confidence = (
        0.30 * engine_match
        + 0.25 * has_transcript_field
        + 0.225 * has_doctor_summary
        + 0.225 * has_patient_summary
    )
    confidence = max(0.0, min(1.0, confidence))

    passed = (
        engine_match == 1.0
        and has_transcript_field == 1.0
        and has_doctor_summary == 1.0
        and has_patient_summary == 1.0
    )

    return TestResult(
        name="Whisper Model",
        passed=passed,
        confidence=confidence,
        details={
            "audio_path": audio_path,
            "audio_generated": generated_audio,
            "engine": payload.get("engine"),
            "transcript_length": len(str(payload.get("transcript", ""))),
            "doctor_summary_length": len(str(payload.get("doctor_summary", ""))),
            "patient_summary_length": len(str(payload.get("patient_summary", ""))),
        },
    )


def print_result(result: TestResult) -> None:
    status = "PASSED" if result.passed else "FAILED"
    print("-" * 80)
    print(f"Test: {result.name}")
    print(f"Status: {status}")
    print(
        f"Confidence: {result.confidence:.3f} ({result.confidence * 100:.1f}%)")
    for key, value in result.details.items():
        print(f"  - {key}: {value}")


def build_result_summary(result: TestResult) -> dict[str, Any]:
    """Create a compact summary payload for report-style output."""
    return {
        "test": result.name,
        "status": "PASSED" if result.passed else "FAILED",
        "confidence": round(result.confidence, 3),
        "confidence_percent": round(result.confidence * 100, 1),
    }


def print_summary_output(agentic_result: TestResult, whisper_result: TestResult, overall_confidence: float) -> None:
    """Print concise summary lines without replacing current detailed outputs."""
    print_header("Summary Output")

    agentic_summary = build_result_summary(agentic_result)
    whisper_summary = build_result_summary(whisper_result)
    overall_summary = {
        "overall_confidence": round(overall_confidence, 3),
        "overall_confidence_percent": round(overall_confidence * 100, 1),
        "overall_status": "PASSED" if agentic_result.passed and whisper_result.passed else "FAILED",
    }

    print(f"Agentic Summary: {agentic_summary}")
    print(f"Whisper Summary: {whisper_summary}")
    print(f"Overall Summary: {overall_summary}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test agentic mode and whisper model with confidence scores"
    )
    parser.add_argument(
        "--base-url", default=DEFAULT_BASE_URL, help="Backend base URL")
    parser.add_argument("--audio-path", default=None,
                        help="Optional WAV file path for whisper test")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print_header("Agentic + Whisper Test Suite")
    print(f"Backend URL: {args.base_url}")

    # Run tests in sequence to avoid overloading the backend.
    agentic_result = test_agentic_mode(args.base_url)
    time.sleep(1.0)
    whisper_result = test_whisper_model(args.base_url, args.audio_path)

    print_result(agentic_result)
    print_result(whisper_result)

    overall_confidence = mean(
        [agentic_result.confidence, whisper_result.confidence])

    print_header("Overall Confidence")
    print(
        f"Overall confidence score: {overall_confidence:.3f} ({overall_confidence * 100:.1f}%)")

    # Additional compact summary output for quick reporting.
    # This is additive and does not replace existing detailed outputs.
    print_summary_output(agentic_result, whisper_result, overall_confidence)

    if agentic_result.passed and whisper_result.passed:
        print("Overall status: PASSED")
        return 0

    print("Overall status: FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
