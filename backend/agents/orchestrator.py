from agents.chat_agent import chat_agent
from agents.summary_agent import summary_agent
from agents.safety_agent import safety_check
from agents.router import route
from memory import add_chat


def run_agent(query, transcript=None):

    action = route(query)

    if action == "summary" and transcript:
        result = summary_agent(transcript)
        return result

    elif action == "chat":
        response = chat_agent(query)
        safe_response = safety_check(response)
        add_chat(query, safe_response)
        return safe_response
