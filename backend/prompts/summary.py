def doctor_summary_prompt(text):
    return f"""
You are a medical assistant.

Extract structured clinical information from this conversation:

{text}

Output format:
- Symptoms:
- Diagnosis:
- Medicines:
- Notes:
"""


def patient_summary_prompt(text):
    return f"""
Explain this medical conversation in simple, easy language for a patient:

{text}

Include:
- What problem is
- What medicine to take
- Any precautions
"""


def doctor_symptom_summary_prompt(symptoms_text):
    return f"""
You are a medical assistant.

The patient has reported symptoms (not a full conversation):
{symptoms_text}

Generate a concise structured clinical summary in this exact format:
- Symptoms:
- Possible Causes:
- Triage Priority:
- Recommended Next Clinical Steps:

Keep it brief and clinical.
Do not prescribe dosage.
"""


def patient_symptom_summary_prompt(symptoms_text):
    return f"""
You are a patient educator.

The user typed these symptoms:
{symptoms_text}

Explain in simple language with this format:
- What these symptoms could mean:
- What to do now at home:
- Warning signs to seek urgent care:

Keep it easy to understand.
provide comman drugs for the symptoms but do not include dosage.
"""
