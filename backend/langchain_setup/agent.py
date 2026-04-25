from langchain_classic.agents import initialize_agent
from langchain_classic.agents import AgentType
from langchain_classic.memory import ConversationBufferMemory

from langchain_setup.tools import tools
from llm import call_llm
import re
import threading
from typing import Any


# Wrap Groq call_llm in a LangChain-compatible LLM interface.
from langchain_classic.llms.base import LLM


class CustomLLM(LLM):
    def _call(self, prompt, stop=None):
        raw_output = call_llm(prompt, stop=stop)

        # Guard against malformed ReAct responses that contain both tool actions
        # and a final answer in the same generation.
        if isinstance(raw_output, str):
            has_action = re.search(r"(^|\n)Action\s*:", raw_output)
            final_match = re.search(
                r"(?:^|\n)Final Answer\s*:\s*(.+)",
                raw_output,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if has_action and final_match:
                final_text = final_match.group(1).strip()
                if final_text:
                    return f"Final Answer: {final_text}"

        return raw_output

    @property
    def _identifying_params(self):
        return {}

    @property
    def _llm_type(self):
        return "custom"


llm = CustomLLM()

# 🧠 Memory
memory = ConversationBufferMemory(memory_key="chat_history")

# 🤖 Agent
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    verbose=False,
    handle_parsing_errors=(
        "Parsing error. Reply in exactly one format: either Action/Action Input "
        "or Final Answer. Do not output both in one step."
    ),
    max_iterations=4,
    early_stopping_method="generate",
    return_intermediate_steps=True,
)


_inflight_lock = threading.Lock()
_inflight_calls: dict[str, dict[str, Any]] = {}


def invoke_agent_merged(question: str):
    """Merge concurrent identical questions into a single LangChain agent call."""
    key = (question or "").strip()
    if not key:
        return agent.invoke({"input": question})

    with _inflight_lock:
        state = _inflight_calls.get(key)
        if state is None:
            state = {
                "event": threading.Event(),
                "waiters": 1,
                "result": None,
                "error": None,
            }
            _inflight_calls[key] = state
            is_owner = True
        else:
            state["waiters"] += 1
            is_owner = False

    if is_owner:
        try:
            state["result"] = agent.invoke({"input": question})
        except Exception as exc:
            state["error"] = exc
        finally:
            state["event"].set()
    else:
        state["event"].wait()

    error = state["error"]
    result = state["result"]

    with _inflight_lock:
        state["waiters"] -= 1
        if state["event"].is_set() and state["waiters"] <= 0:
            _inflight_calls.pop(key, None)

    if error is not None:
        raise error

    return result
