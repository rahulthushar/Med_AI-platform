from fastapi import FastAPI, WebSocket, UploadFile, File, HTTPException
import os
import tempfile
import logging
from pathlib import Path
from pydantic import BaseModel
from llm import call_llm
from speech import transcribe_wav_file
from whisper_transcribe import transcribe_audio
from fastapi.middleware.cors import CORSMiddleware
from agents.orchestrator import run_agent
from agents.prescription_agent import extract_medicines_from_transcript
from agents.ai_prescription_agent import generate_ai_prescription
from prescription_reader import read_prescription
from memory import update_memory, get_memory
from langchain_setup.agent import invoke_agent_merged

# Import prompts
from prompts.summary import (
    doctor_summary_prompt,
    patient_summary_prompt,
    doctor_symptom_summary_prompt,
    patient_symptom_summary_prompt,
)
from prompts.chatbot import chatbot_prompt
from prompts.speaker import speaker_recognition_prompt

# Import RAG system
from rag_system import get_rag_system, retrieve_context

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all (for development)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== RAG System Initialization ====================


@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup."""
    logger.info("🚀 Starting up Med AI Backend...")
    try:
        rag_system = get_rag_system()
        if rag_system.initialize():
            logger.info("✅ RAG System initialized successfully")
        else:
            logger.warning(
                "⚠️  RAG System initialization failed - continuing without RAG")
    except Exception as e:
        logger.error(f"❌ Error initializing RAG: {str(e)}")

# =====================================================================

# -----------------------------
# Request Models (IMPORTANT)
# -----------------------------


class TextRequest(BaseModel):
    text: str


class ChatRequest(BaseModel):
    question: str
    context: str = ""  # optional - uses RAG if empty


class RetrievalRequest(BaseModel):
    query: str
    top_k: int = 3


class PrescriptionRequest(BaseModel):
    transcript: str = ""
    symptoms: str = ""


class SymptomSummaryRequest(BaseModel):
    symptoms: str

# -----------------------------
# Routes
# -----------------------------


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), stt_engine: str = "whisper"):

    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    try:
        if stt_engine == "whisper":
            text = transcribe_audio(file_path)
        elif stt_engine == "vosk":
            text = transcribe_wav_file(file_path)
        else:
            raise HTTPException(
                status_code=400,
                detail="Invalid stt_engine. Use 'whisper' or 'vosk'.",
            )

        doctor_summary = call_llm(doctor_summary_prompt(text))
        patient_summary = call_llm(patient_summary_prompt(text))
        speaker_recognition = call_llm(speaker_recognition_prompt(text))
        medicines = extract_medicines_from_transcript(text)

        update_memory(
            transcript=text,
            doctor=doctor_summary,
            patient=patient_summary,
            medicines=medicines,
        )

        return {
            "engine": stt_engine,
            "transcript": text,
            "doctor_summary": doctor_summary,
            "patient_summary": patient_summary,
            "speaker_recognition": speaker_recognition,
            "medicines": medicines,

            # "after generating summaries": "done"

        }
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@app.get("/")
def home():
    return {"message": "Med AI Backend Running"}

# -----------------------------
# Test LLM
# -----------------------------


@app.get("/test-llm")
def test_llm():
    prompt = "Explain fever in simple terms"
    return {"response": call_llm(prompt)}

# -----------------------------
# Summarization Endpoint
# -----------------------------


@app.post("/summarize")
def summarize(request: TextRequest):
    text = request.text

    doctor_prompt = doctor_summary_prompt(text)
    patient_prompt = patient_summary_prompt(text)

    doctor_summary = call_llm(doctor_prompt)
    patient_summary = call_llm(patient_prompt)

    return {
        "doctor_summary": doctor_summary,
        "patient_summary": patient_summary
    }


@app.post("/summarize-symptoms")
def summarize_symptoms(request: SymptomSummaryRequest):
    symptoms_text = request.symptoms.strip()

    if not symptoms_text:
        raise HTTPException(
            status_code=400, detail="Symptoms text is required")

    doctor_summary = call_llm(doctor_symptom_summary_prompt(symptoms_text))
    patient_summary = call_llm(patient_symptom_summary_prompt(symptoms_text))

    return {
        "doctor_summary": doctor_summary,
        "patient_summary": patient_summary,
        "input_type": "symptoms",
    }


@app.post("/speaker-recognition")
def speaker_recognition(request: TextRequest):
    diarized_text = call_llm(speaker_recognition_prompt(request.text))
    return {"speaker_recognition": diarized_text}

# -----------------------------
# =====================================================================
# Chatbot Endpoint
# =====================================================================


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        result = invoke_agent_merged(request.question)
        thinking_trace = []
        tool_observations = []

        if isinstance(result, dict):
            response = (
                result.get("output")
                or result.get("final_answer")
                or result.get("answer")
                or str(result)
            )

            for step in result.get("intermediate_steps", []):
                if not isinstance(step, tuple) or len(step) != 2:
                    continue
                action, observation = step
                raw_action_log = getattr(action, "log", "")
                if raw_action_log:
                    thinking_trace.append(raw_action_log)
                observation_text = str(observation)
                thinking_trace.append(observation_text)
                if observation_text.strip():
                    tool_observations.append(observation_text.strip())
        else:
            response = str(result)

        # If the agent stops with an unfinished Action trace instead of a final answer,
        # finalize once using gathered tool observations without changing the chat workflow.
        if (
            isinstance(response, str)
            and "Action:" in response
            and "Final Answer:" not in response
        ):
            observations_block = "\n\n".join(
                tool_observations[-3:]) if tool_observations else "No tool observations available."
            finalization_prompt = f"""
You are finalizing a medical assistant answer from tool outputs.

User Question:
{request.question}

Tool Observations:
{observations_block}

Return only the final answer for the user.
Do not include Thought, Action, Action Input, Observation, or Final Answer labels.
If observations are limited, answer conservatively and mention uncertainty.
"""
            finalized_response = call_llm(finalization_prompt)
            if isinstance(finalized_response, str) and finalized_response.strip() and not finalized_response.startswith("Error:"):
                response = finalized_response.strip()
                thinking_trace.append(
                    "Auto-finalized response from tool observations.")

        return {
            "response": response,
            "source": "langchain",
            "thinking": thinking_trace,
        }
    except Exception as e:
        logger.exception("LangChain chat error, falling back to orchestrator")
        fallback = run_agent(request.question)
        return {
            "response": fallback,
            "source": "fallback-orchestrator",
            "error": str(e),
            "thinking": [str(e)] if str(e) else [],
        }


@app.post("/ai-prescription")
def ai_prescription(request: PrescriptionRequest):
    memory = get_memory()
    transcript = request.transcript.strip() if request.transcript else ""
    symptoms = request.symptoms.strip() if request.symptoms else ""

    if symptoms and not transcript:
        transcript = f"Patient reports the following symptoms: {symptoms}"

    if not transcript:
        transcript = memory.get("transcript", "")

    if not transcript:
        raise HTTPException(
            status_code=400,
            detail="No doctor-patient conversation found. Please transcribe audio first or pass transcript.",
        )

    result = generate_ai_prescription(transcript)
    if request.transcript.strip():
        result["transcript_source"] = "request"
    elif symptoms:
        result["transcript_source"] = "symptoms"
    else:
        result["transcript_source"] = "memory"
    return result


@app.post("/prescription/read")
async def prescription_read(file: UploadFile = File(...)):
    """Read text from uploaded prescription image/PDF and extract medicines."""
    suffix = Path(file.filename or "prescription").suffix or ".tmp"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="rx_") as tmp:
        temp_path = tmp.name
        tmp.write(await file.read())

    try:
        extracted_text = read_prescription(temp_path)
        medicines = extract_medicines_from_transcript(extracted_text)

        return {
            "filename": file.filename,
            "characters": len(extracted_text),
            "extracted_text": extracted_text,
            "medicines": medicines,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.exception("Prescription read failed")
        raise HTTPException(
            status_code=500, detail=f"Prescription read failed: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
# =====================================================================
# RAG System Endpoints
# =====================================================================


@app.post("/retrieve")
def retrieve(request: RetrievalRequest):
    """
    Manually retrieve medical context for a query.
    Useful for debugging or custom RAG workflows.
    """
    context = retrieve_context(request.query, top_k=request.top_k)

    return {
        "query": request.query,
        "context": context,
        "chunks_retrieved": len(context.split("**Source")) - 1 if context else 0
    }


@app.get("/rag/status")
def rag_status():
    """Get RAG system status."""
    rag = get_rag_system()
    status = rag.get_status()

    return {
        "rag_system": status,
        "message": "RAG system is ready" if status["initialized"] else "RAG system not initialized"
    }


@app.post("/rag/rebuild")
def rag_rebuild():
    """Rebuild RAG index from PDFs (clears cache)."""
    try:
        import shutil
        rag = get_rag_system()

        # Clear cache
        cache_dir = rag.cache_dir
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            logger.info(f"Cleared cache: {cache_dir}")

        # Reinitialize
        rag._initialized = False
        rag.chunks = []
        rag.chunk_metadata = []
        rag.faiss_index = None

        if rag.initialize():
            status = rag.get_status()
            return {
                "status": status,
                "message": "✅ RAG index rebuilt successfully"
            }
        else:
            return {
                "status": rag.get_status(),
                "message": "❌ Failed to rebuild RAG index"
            }
    except Exception as e:
        return {
            "error": str(e),
            "message": "❌ Error rebuilding RAG index"
        }
