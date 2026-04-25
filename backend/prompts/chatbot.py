def chatbot_prompt(question, context, medicines=None):
    medicines_line = ", ".join(medicines) if medicines else "None"
    return f"""
You are a helpful medical assistant.

Patient question:
{question}

Extracted prescription medicines from transcript:
{medicines_line}

Context (doctor conversation + medical info):
{context}

Prioritize the extracted medicines when answering.
Use the provided medical context to explain medical significance, indications, common side effects,
and key precautions in simple terms.
If context is missing for a medicine, clearly say that and avoid guessing.

Answer clearly and safely.
Avoid giving dangerous advice.
"""
