"""Explicitly authorized online TTS and speech recognition for a generic sample."""

import argparse
import subprocess
from ml_specialist.assistant_pt import synthesize_external, recognize_external
from ml_specialist.common import outdir, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="outputs")
    p.add_argument(
        "--allow-network",
        action="store_true",
        required=True,
        help="Send generic sample text and synthesized audio to external services",
    )
    a = p.parse_args()
    d = outdir(a.output)
    synthesize_external(
        "Como avaliar um modelo de aprendizado de máquina?", d / "assistant-sample.mp3"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(d / "assistant-sample.mp3"),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(d / "assistant-sample.wav"),
        ],
        check=True,
    )
    transcript = recognize_external(d / "assistant-sample.wav")
    write_json(
        d / "voice-services.json",
        {
            "gTTS": {"status": "EXECUTED"},
            "SpeechRecognition_google": {"status": "EXECUTED", "transcript": transcript},
        },
    )
    print(transcript)


if __name__ == "__main__":
    main()
