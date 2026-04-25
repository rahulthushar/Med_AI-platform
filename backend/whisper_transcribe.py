from faster_whisper import WhisperModel

# Load lightweight model (IMPORTANT for RAM)
model = WhisperModel("small", compute_type="int8")


def transcribe_audio(file_path: str):
    segments, _ = model.transcribe(file_path)

    text = ""
    for segment in segments:
        text += segment.text + " "

    return text.strip()
