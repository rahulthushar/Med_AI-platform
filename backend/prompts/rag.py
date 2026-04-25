def rag_prompt(query, retrieved_docs):
    return f"""
Answer the question using the medical information below.

Question:
{query}

Medical Data:
{retrieved_docs}

Give a clear and accurate answer.
"""
