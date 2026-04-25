def safety_check(response):
    risky_words = ["kill", "dangerous", "unsafe"]

    for word in risky_words:
        if word in response.lower():
            return "⚠️ Please consult a doctor for safe medical advice."

    return response
