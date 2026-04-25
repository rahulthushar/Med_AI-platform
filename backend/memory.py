# Simple in-memory storage (can upgrade to DB later)

memory_store = {
    "transcript": "",
    "doctor_summary": "",
    "patient_summary": "",
    "medicines": [],
    "chat_history": []
}


def update_memory(transcript=None, doctor=None, patient=None, medicines=None):
    if transcript:
        memory_store["transcript"] = transcript
    if doctor:
        memory_store["doctor_summary"] = doctor
    if patient:
        memory_store["patient_summary"] = patient
    if medicines is not None:
        memory_store["medicines"] = medicines


def add_chat(user, bot):
    memory_store["chat_history"].append({
        "user": user,
        "bot": bot
    })


def get_memory():
    return memory_store
