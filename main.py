import whisperx
from dotenv import load_dotenv
import os
load_dotenv()


HF_TOKEN = os.getenv("HF_TOKEN")
AUDIO_FILE = "C:/percorso/al/file.mp3"


# 1. Trascrizione
model = whisperx.load_model("large-v3", device="cpu", compute_type="int8", language="it")
audio = whisperx.load_audio(AUDIO_FILE)
result = model.transcribe(audio, batch_size=16)

# 2. Allineamento parola per parola
align_model, metadata = whisperx.load_align_model(language_code="it", device="cpu")
result = whisperx.align(result["segments"], align_model, metadata, audio, "cpu")

# 3. Diarizzazione
diarize_model = whisperx.DiarizationPipeline(use_auth_token=HF_TOKEN, device="cpu")
diarize_segments = diarize_model(audio, min_speakers=2, max_speakers=2)
result = whisperx.assign_word_speakers(diarize_segments, result)

# 4. Output
for seg in result["segments"]:
    speaker = seg.get("speaker", "UNKNOWN")
    print(f"[{seg['start']:.1f}s → {seg['end']:.1f}s] {speaker}: {seg['text'].strip()}")