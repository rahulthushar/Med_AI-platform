def speaker_recognition_prompt(text):
    return f"""
You are a medical conversation analyst.

Given the transcript below, identify speaker turns and rewrite it as a clean dialogue.
Use only two labels unless the transcript clearly has more voices:
- Doctor
- Patient

Rules:
1. Do not invent medical facts.
2. Keep the same meaning as the source text.
3. Remove filler words and obvious speech noise where possible.
4. If speaker identity is uncertain, use Speaker 1 / Speaker 2 labels.
5. Keep output concise and readable.

Transcript:
{text}

Output format:
Doctor: ...
Patient: ...
"""
