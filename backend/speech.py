import os
import json
import re
import wave
from vosk import Model, KaldiRecognizer

BASE_DIR = os.path.dirname(__file__)

MODEL_PATH = os.path.join(BASE_DIR, "models", "vosk-model")

print("MODEL PATH:", MODEL_PATH)  # DEBUG

model = Model(MODEL_PATH)
_stream_recognizer = KaldiRecognizer(model, 16000)
_last_partial = ""


def _normalize_text(text: str) -> str:
    # Keep only readable characters and collapse accidental repeated words.
    cleaned = re.sub(r"\s+", " ", text).strip().lower()
    cleaned = re.sub(r"[^a-z0-9\s'.,?!-]", "", cleaned)

    tokens = cleaned.split()
    if not tokens:
        return ""

    deduped = [tokens[0]]
    for token in tokens[1:]:
        if token != deduped[-1]:
            deduped.append(token)

    return " ".join(deduped).strip()


def transcribe_wav_file(file_path: str) -> str:
    with wave.open(file_path, "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()

        if channels != 1:
            raise ValueError("Vosk expects mono audio (1 channel).")
        if sample_width != 2:
            raise ValueError("Vosk expects 16-bit PCM WAV audio.")

        recognizer = KaldiRecognizer(model, frame_rate)
        recognizer.SetWords(False)

        final_chunks = []

        while True:
            data = wav_file.readframes(4000)
            if len(data) == 0:
                break

            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").strip()
                if text:
                    final_chunks.append(text)

        tail = json.loads(recognizer.FinalResult())
        tail_text = tail.get("text", "").strip()
        if tail_text:
            final_chunks.append(tail_text)

    combined = " ".join(final_chunks).strip()
    return _normalize_text(combined)


def process_audio(data):
    # Keep compatibility for any old streaming code paths.
    global _last_partial

    if _stream_recognizer.AcceptWaveform(data):
        result = json.loads(_stream_recognizer.Result())
        final_text = _normalize_text(result.get("text", ""))
        _last_partial = ""
        return final_text

    partial = json.loads(_stream_recognizer.PartialResult())
    partial_text = _normalize_text(partial.get("partial", ""))

    if partial_text == _last_partial:
        return ""

    _last_partial = partial_text
    return partial_text
