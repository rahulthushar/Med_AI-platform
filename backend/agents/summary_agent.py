from llm import call_llm
from prompts.summary import doctor_summary_prompt, patient_summary_prompt


def summary_agent(text):
    doctor = call_llm(doctor_summary_prompt(text))
    patient = call_llm(patient_summary_prompt(text))

    return {
        "doctor": doctor,
        "patient": patient
    }
