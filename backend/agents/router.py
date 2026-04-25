def route(query):
    query = query.lower()

    if "summary" in query:
        return "summary"

    elif "medicine" in query or "take" in query:
        return "chat"

    else:
        return "chat"
