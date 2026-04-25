import json
import re

from llm import call_llm


def _normalize_medicine_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name).strip(" .,:;\"'()[]{}")
    if not cleaned:
        return ""
    return cleaned.title()


def _fallback_extract_medicines(transcript: str):
    # Regex fallback for common medicine naming patterns when JSON extraction fails.
    token_pattern = re.compile(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|[a-z]+(?:pril|sartan|statin|cillin|azole|olol|formin|oxetine))\b"
    )
    candidates = token_pattern.findall(transcript or "")
    ignore = {
        "Doctor", "Patient", "Morning", "Evening", "Night", "Tablet", "Capsule",
        "Medicine", "Medication", "Dose", "Mg", "Ml", "Daily", "Twice", "Once",
    }

    medicines = []
    seen = set()
    for candidate in candidates:
        normalized = _normalize_medicine_name(candidate)
        if not normalized or normalized in ignore:
            continue
        if normalized.lower() in seen:
            continue
        seen.add(normalized.lower())
        medicines.append(normalized)

    return medicines[:10]


def extract_medicines_from_transcript(transcript: str):
    if not transcript or not transcript.strip():
        return []

    prompt = f"""
Extract prescribed or currently taken medicines from the transcript.
Return ONLY valid JSON as an array of strings.

Rules:
- Include medicine/drug names only.
- Exclude dosage, timing, and frequency text.
- Exclude non-medicine words.
- If none found, return []

Transcript:
{transcript}
"""

    llm_response = call_llm(prompt).strip()

    try:
        start = llm_response.find("[")
        end = llm_response.rfind("]")
        if start == -1 or end == -1:
            raise ValueError("No JSON array in response")

        parsed = json.loads(llm_response[start:end + 1])
        if not isinstance(parsed, list):
            raise ValueError("Parsed output is not a list")

        medicines = []
        seen = set()
        for item in parsed:
            if not isinstance(item, str):
                continue
            normalized = _normalize_medicine_name(item)
            if not normalized:
                continue
            if normalized.lower() in seen:
                continue
            seen.add(normalized.lower())
            medicines.append(normalized)

        return medicines[:10]
    except Exception:
        return _fallback_extract_medicines(transcript)
