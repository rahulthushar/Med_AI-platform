import json
import re

from llm import call_llm
from rag_system import retrieve_context


def _extract_json_list(text: str):
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None

    try:
        data = json.loads(text[start:end + 1])
    except Exception:
        return None

    if not isinstance(data, list):
        return None

    symptoms = []
    seen = set()
    for item in data:
        if not isinstance(item, str):
            continue
        cleaned = re.sub(r"\s+", " ", item).strip(" .,:;\"'()[]{}")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        symptoms.append(cleaned)
    return symptoms


def extract_symptoms_from_conversation(transcript: str):
    if not transcript or not transcript.strip():
        return []

    prompt = f"""
Extract only patient symptoms from this doctor-patient conversation.
Return ONLY a JSON array of strings.

Rules:
- Include only symptom names.
- Do not include diagnoses, medicines, dosage, tests, or advice.
- Keep each symptom short (1-4 words).
- If none found, return []

Conversation:
{transcript}
"""

    response = call_llm(prompt)
    symptoms = _extract_json_list(response)
    if symptoms is not None:
        return symptoms[:10]

    # Basic fallback symptom dictionary if the LLM output is malformed.
    fallback_terms = [
        "fever", "cough", "headache", "sore throat", "nausea", "vomiting",
        "diarrhea", "abdominal pain", "chest pain", "shortness of breath",
        "fatigue", "dizziness", "body pain", "runny nose", "joint pain",
    ]
    lower_text = transcript.lower()
    found = [term for term in fallback_terms if term in lower_text]
    return found[:10]


def generate_ai_prescription(transcript: str):
    symptoms = extract_symptoms_from_conversation(transcript)

    rag_sections = []
    for symptom in symptoms[:5]:
        query = (
            f"evidence-based medications and precautions for symptom: {symptom}; "
            f"include contraindications and common side effects"
        )
        context = retrieve_context(query, top_k=3)
        if context:
            rag_sections.append(f"Symptom: {symptom}\n{context}")

    rag_context = "\n\n".join(rag_sections)

    generation_prompt = f"""
You are a medical AI assistant that drafts a prescription suggestion for clinician review.
Use only the provided conversation and RAG medical context.

Conversation:
{transcript}

Identified Symptoms:
{', '.join(symptoms) if symptoms else 'None'}

RAG Medical Context:
{rag_context if rag_context else 'No retrieved context available.'}

Write a concise output with these sections:
1) Symptoms Identified
2) Identify the most prbeble diagnses.
3) Suggested Medicines (include common option names/classes relevant to symptoms)
4) Important Safety Notes (contraindications or caution)
5) Doctor Review Note (must state this is not a final prescription)
6) explain the summary as you are donald trump and you are talking to an dumb immigrant


Do not fabricate patient-specific dosage.
"""

    ai_prescription = call_llm(generation_prompt)

    return {
        "symptoms": symptoms,
        "ai_prescription": ai_prescription,
        "rag_context_used": bool(rag_context),
    }
