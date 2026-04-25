from groq import Groq
import os
from pathlib import Path
from typing import Optional, Sequence
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)


def _get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY")
    return Groq(api_key=api_key)


def call_llm(prompt: str, stop: Optional[Sequence[str]] = None) -> str:
    try:
        request_kwargs = {
            "messages": [{"role": "user", "content": prompt}],
            "model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        }
        if stop:
            request_kwargs["stop"] = list(stop)

        chat_completion = _get_client().chat.completions.create(**request_kwargs)

        return (chat_completion.choices[0].message.content or "").strip()

    except Exception as e:
        return f"Error: {str(e)}"
