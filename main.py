import pandas as pd
import torch
import whisperx
from pyannote.audio import Pipeline
from dotenv import load_dotenv
import os
load_dotenv()
from pathlib import Path
import argparse
import json
import time



def run_model(
    whisperx_audio, 
    model, align_model, metadata, diarize_model,
    _min_speakers=1, _max_speakers=2
    ):
    # 1. Trascrizione
    result = model.transcribe(whisperx_audio, batch_size=16)

    # 2. Allineamento parola per parola
    result = whisperx.align(result["segments"], align_model, metadata, whisperx_audio, "cpu")

    # 3. Diarizzazione
    diarize_segments = diarize_model({
        "waveform":torch.from_numpy(whisperx_audio).unsqueeze(0),
        "sample_rate":16000
    }, min_speakers=_min_speakers, max_speakers=_max_speakers)

    # Converti DiarizeOutput in DataFrame
    diarize_df = pd.DataFrame([
        {"start": segment.start, "end": segment.end, "speaker": speaker}
        for segment, _, speaker in diarize_segments.speaker_diarization.itertracks(yield_label=True)
    ])
    result = whisperx.assign_word_speakers(diarize_df, result)
    return result


def fmt_duration(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    else:
        return f"{s}s"


def process_audio_file(sourcePath, targetPath, model, align_model, metadata, diarize_model, min_speakers=1, max_speakers=2, format="text"):
    whisperx_audio = whisperx.load_audio(sourcePath)
    
    t_start = time.time()
    result = run_model(whisperx_audio, model, align_model, metadata, diarize_model, min_speakers, max_speakers)
    elapsed = time.time() - t_start

    def segments_to_text(segments):
        return "\n".join(
            f"[{seg['start']:.1f}s → {seg['end']:.1f}s] {seg.get('speaker', 'UNKNOWN')}: {seg['text'].strip()}"
            for seg in segments
        )

    if format == "print":
        print(segments_to_text(result["segments"]))
    elif format == "text":
        with open(targetPath.with_suffix(".txt"), "w", encoding="utf-8") as f:
            f.write(segments_to_text(result["segments"]))
        print("Result saved to:", targetPath.with_suffix(".txt"))
    elif format == "json":
        with open(targetPath.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("Result saved to:", targetPath.with_suffix(".json"))
    else:
        raise ValueError(f"Unknown format '{format}'. Use 'print', 'text' or 'json'.")

    print(f"Completed in {fmt_duration(elapsed)}")
    return elapsed



#-----MAIN-----#
print("### WhisperX Audio Processing Script ###")

# Arguments
parser = argparse.ArgumentParser(description="WhisperX transcription + diarization")
parser.add_argument("--file", default=None, help="Path to audio file")
parser.add_argument("--dir", default=None, help="Path to a directory containing audio files")
parser.add_argument("--output", default=None, help="Path to output file or dir")
parser.add_argument("--format", default=None, choices=["print", "text", "json"], help="Output format: print, text, or json (default: text)")
parser.add_argument("--language", default=None, help="Language code (default: it)")
parser.add_argument("--min-speakers", type=int, default=None)
parser.add_argument("--max-speakers", type=int, default=None)
args = parser.parse_args()

HF_TOKEN = os.getenv("HF_TOKEN")
LANGUAGE = args.language or os.getenv("LANGUAGE", "it")
MIN_SPEAKERS = args.min_speakers or int(os.getenv("MIN_SPEAKERS", "1"))
MAX_SPEAKERS = args.max_speakers or int(os.getenv("MAX_SPEAKERS", "2"))
FORMAT = args.format or os.getenv("FORMAT", "text")
DEFAULT_SOURCE_DIR = os.getenv("SOURCE_DIR", Path(__file__).parent / "test_data")

# Creazione modelli
print("Loading models...")
model = whisperx.load_model("large-v3", device="cpu", compute_type="int8", language=LANGUAGE)
align_model, metadata = whisperx.load_align_model(language_code=LANGUAGE, device="cpu")
diarize_model = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN
)
diarize_model.to(torch.device("cpu"))


# execute
if args.file:
    sourcePath = Path(args.file)
    targetPath = Path(args.output) if args.output else sourcePath.with_suffix(".txt")
    print("Processing audio file:", sourcePath, "...")
    t_start = time.time()
    process_audio_file(sourcePath, targetPath, model, align_model, metadata, diarize_model, MIN_SPEAKERS, MAX_SPEAKERS, FORMAT)
    print(f"Total time: {fmt_duration(time.time() - t_start)}")

else:
    sourceDir = Path(args.dir or DEFAULT_SOURCE_DIR)
    targetDir = Path(args.output) if args.output else sourceDir / "output"
    targetDir.mkdir(parents=True, exist_ok=True)

    valid_files = []
    for audio_file in sourceDir.iterdir():
        if audio_file.suffix.lower() in {".wav", ".mp3"}:
            valid_files.append(audio_file)
        else:
            print(f"Skipping non-audio file: {audio_file.name}")

    print(f"Processing {len(valid_files)} audio files in directory: {sourceDir} ...")

    t_total_start = time.time()
    failed = []

    for i, audio_file in enumerate(valid_files, start=1):
        source_file_path = audio_file.resolve()
        target_file_path = (targetDir / audio_file.with_suffix("").name).resolve()
        print(f"#[{i}/{len(valid_files)}] {audio_file.name} ...")
        try:
            process_audio_file(source_file_path, target_file_path, model, align_model, metadata, diarize_model, MIN_SPEAKERS, MAX_SPEAKERS, FORMAT)
        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append((audio_file.name, str(e)))

    total_elapsed = time.time() - t_total_start
    print(f"\nDone. Total time: {fmt_duration(total_elapsed)}")

    if failed:
        print(f"\nFailed files ({len(failed)}/{len(valid_files)}):")
        for name, error in failed:
            print(f"  - {name}: {error}")
    else:
        print(f"All {len(valid_files)} files processed successfully.")