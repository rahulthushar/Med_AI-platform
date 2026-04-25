from rag_system import retrieve_context as retrieve
from llm import call_llm
from prompts.chatbot import chatbot_prompt
from memory import get_memory


def chat_agent(question):
    context = retrieve(question)

    memory = get_memory()
    medicines = memory.get("medicines", [])

    medicine_contexts = []
    for medicine in medicines[:5]:
        med_query = (
            f"medical significance, indications, side effects, contraindications, contents, drugname"
            f"and precautions of {medicine}"
        )
        med_context = retrieve(med_query)
        if med_context:
            medicine_contexts.append(f"{medicine}:\n{med_context}")

    medicine_context_block = "\n\n".join(
        medicine_contexts) if medicine_contexts else ""
    medicine_list = ", ".join(medicines) if medicines else "None extracted"

    full_context = f"""
Previous Transcript:
{memory['transcript']}

Doctor Summary:
{memory['doctor_summary']}

Patient Summary:
{memory['patient_summary']}

Extracted Medicines:
{medicine_list}

Medicine Significance Context:
{medicine_context_block}

Relevant Medical Info:
{context}
"""

    prompt = chatbot_prompt(question, full_context, medicines)

    return call_llm(prompt)
