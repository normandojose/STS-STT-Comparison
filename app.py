"""Voice AI Latency Comparison — STS (Streaming) vs STT+TTS (Sequential)."""

import os
import time
import uuid
import logging
import threading

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from config import Config

app = Flask(__name__)
app.config.from_object(Config)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ---------------------------------------------------------------------------
# Azure Speech helpers
# ---------------------------------------------------------------------------

def _get_auth_token():
    """Get an Entra ID access token for Azure Speech Services."""
    from azure.identity import DefaultAzureCredential

    credential = DefaultAzureCredential()
    token = credential.get_token("https://cognitiveservices.azure.com/.default")
    return token.token


def _get_speech_config():
    import azure.cognitiveservices.speech as speechsdk

    auth_token = _get_auth_token()
    resource_id = app.config["AZURE_SPEECH_RESOURCE_ID"]

    aad_token = f"aad#{resource_id}#{auth_token}"

    custom_domain = app.config["AZURE_SPEECH_CUSTOM_DOMAIN"]
    endpoint = f"https://{custom_domain}.cognitiveservices.azure.com"
    speech_config = speechsdk.SpeechConfig(endpoint=endpoint)
    speech_config.authorization_token = aad_token
    return speech_config


# ---------------------------------------------------------------------------
# STT helper (single-shot, used by the Sequential pipeline)
# ---------------------------------------------------------------------------

def azure_stt(audio_bytes: bytes) -> dict:
    """Run Azure STT on audio bytes and return transcript + latency."""
    import azure.cognitiveservices.speech as speechsdk
    import wave
    import io

    speech_config = _get_speech_config()
    speech_config.speech_recognition_language = "en-US"

    try:
        wav_io = io.BytesIO(audio_bytes)
        with wave.open(wav_io, "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            pcm_data = wf.readframes(wf.getnframes())

        logger.info("STT audio: %d Hz, %d ch, %d-bit, %d bytes PCM",
                     sample_rate, channels, sample_width * 8, len(pcm_data))

        audio_format = speechsdk.audio.AudioStreamFormat(
            samples_per_second=sample_rate,
            bits_per_sample=sample_width * 8,
            channels=channels,
        )
        push_stream = speechsdk.audio.PushAudioInputStream(stream_format=audio_format)
        push_stream.write(pcm_data)
        push_stream.close()

        audio_config = speechsdk.audio.AudioConfig(stream=push_stream)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config, audio_config=audio_config
        )

        start = time.perf_counter()
        result = recognizer.recognize_once()
        elapsed = time.perf_counter() - start

        del recognizer
        del audio_config

        logger.info("STT result reason: %s", result.reason)

        transcript = ""
        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            transcript = result.text
        elif result.reason == speechsdk.ResultReason.NoMatch:
            transcript = "(no speech recognized)"
        elif result.reason == speechsdk.ResultReason.Canceled:
            cancellation = result.cancellation_details
            logger.error("STT canceled: %s – %s", cancellation.reason, cancellation.error_details)
            return {
                "latency_ms": round(elapsed * 1000),
                "transcript": "",
                "error": f"STT canceled: {cancellation.reason} – {cancellation.error_details}",
            }

        return {"latency_ms": round(elapsed * 1000), "transcript": transcript}
    except Exception as e:
        logger.exception("Azure STT error")
        return {"latency_ms": None, "transcript": "", "error": str(e)}


# ---------------------------------------------------------------------------
# STS Streaming helper (continuous STT with overlapped TTS)
# ---------------------------------------------------------------------------

def azure_sts_streaming(audio_bytes: bytes, voice: str = "en-US-JennyNeural") -> dict:
    """Run streaming STS: continuous STT recognition that fires TTS as soon as
    speech is recognized, overlapping the two steps.

    Returns a dict with stt_latency_ms (time to first recognition),
    tts_latency_ms, total_latency_ms (wall-clock from start to TTS complete),
    transcript, and audio_url.
    """
    import azure.cognitiveservices.speech as speechsdk
    import wave
    import io

    speech_config = _get_speech_config()
    speech_config.speech_recognition_language = "en-US"

    try:
        wav_io = io.BytesIO(audio_bytes)
        with wave.open(wav_io, "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            pcm_data = wf.readframes(wf.getnframes())

        audio_format = speechsdk.audio.AudioStreamFormat(
            samples_per_second=sample_rate,
            bits_per_sample=sample_width * 8,
            channels=channels,
        )
        push_stream = speechsdk.audio.PushAudioInputStream(stream_format=audio_format)

        audio_config = speechsdk.audio.AudioConfig(stream=push_stream)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config, audio_config=audio_config
        )

        # Shared state for the streaming pipeline
        result_holder = {
            "transcript": "",
            "stt_latency_ms": None,
            "tts_result": None,
            "error": None,
        }
        done_event = threading.Event()
        tts_thread = None

        pipeline_start = time.perf_counter()

        def on_recognized(evt):
            """Fired when continuous STT produces a final recognition."""
            nonlocal tts_thread
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                text = evt.result.text
                if text and text.strip():
                    stt_elapsed = time.perf_counter() - pipeline_start
                    result_holder["transcript"] = text
                    result_holder["stt_latency_ms"] = round(stt_elapsed * 1000)
                    logger.info("STS streaming: recognized '%s' at %d ms",
                                text, result_holder["stt_latency_ms"])
                    # Fire TTS immediately in a separate thread (overlap)
                    tts_thread = threading.Thread(
                        target=_run_tts_for_streaming,
                        args=(text, voice, result_holder),
                        daemon=True,
                    )
                    tts_thread.start()

        def on_canceled(evt):
            if evt.cancellation_details.reason == speechsdk.CancellationReason.Error:
                result_holder["error"] = (
                    f"STT canceled: {evt.cancellation_details.reason} – "
                    f"{evt.cancellation_details.error_details}"
                )
            done_event.set()

        def on_session_stopped(evt):
            done_event.set()

        recognizer.recognized.connect(on_recognized)
        recognizer.canceled.connect(on_canceled)
        recognizer.session_stopped.connect(on_session_stopped)

        recognizer.start_continuous_recognition()

        # Feed audio data into the push stream
        push_stream.write(pcm_data)
        push_stream.close()

        # Wait for recognition session to complete
        done_event.wait(timeout=30)
        recognizer.stop_continuous_recognition()

        # Wait for overlapped TTS to finish
        if tts_thread is not None:
            tts_thread.join(timeout=30)

        total_elapsed = round((time.perf_counter() - pipeline_start) * 1000)

        del recognizer
        del audio_config

        transcript = result_holder["transcript"]
        if result_holder["error"]:
            return {
                "stt_latency_ms": result_holder["stt_latency_ms"],
                "tts_latency_ms": None,
                "total_latency_ms": total_elapsed,
                "transcript": transcript,
                "error": result_holder["error"],
            }

        if not transcript or transcript == "(no speech recognized)":
            return {
                "stt_latency_ms": result_holder["stt_latency_ms"],
                "tts_latency_ms": None,
                "total_latency_ms": total_elapsed,
                "transcript": transcript or "(no speech recognized)",
                "error": "No speech recognized",
            }

        tts_r = result_holder["tts_result"] or {}
        return {
            "stt_latency_ms": result_holder["stt_latency_ms"],
            "tts_latency_ms": tts_r.get("latency_ms"),
            "total_latency_ms": total_elapsed,
            "transcript": transcript,
            "audio_url": tts_r.get("audio_url"),
        }
    except Exception as e:
        logger.exception("Azure STS streaming error")
        return {
            "stt_latency_ms": None,
            "tts_latency_ms": None,
            "total_latency_ms": None,
            "transcript": "",
            "error": str(e),
        }


def _run_tts_for_streaming(text: str, voice: str, result_holder: dict):
    """Run TTS in a thread for the streaming STS pipeline."""
    try:
        tts_result = azure_tts(text, voice)
        result_holder["tts_result"] = tts_result
    except Exception as e:
        logger.exception("TTS error in streaming pipeline")
        result_holder["error"] = str(e)


# ---------------------------------------------------------------------------
# TTS helper
# ---------------------------------------------------------------------------

def azure_tts(text: str, voice: str = "en-US-JennyNeural") -> dict:
    """Run Azure TTS and return audio file URL + latency."""
    import azure.cognitiveservices.speech as speechsdk

    speech_config = _get_speech_config()
    speech_config.speech_synthesis_voice_name = voice

    filename = f"tts_{uuid.uuid4().hex}.wav"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    audio_config = speechsdk.audio.AudioOutputConfig(filename=filepath)

    try:
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=speech_config, audio_config=audio_config
        )

        start = time.perf_counter()
        result = synthesizer.speak_text_async(text).get()
        elapsed = time.perf_counter() - start

        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            return {
                "latency_ms": round(elapsed * 1000),
                "audio_url": f"/audio/{filename}",
                "audio_size_bytes": os.path.getsize(filepath),
            }
        else:
            cancellation = result.cancellation_details
            return {
                "latency_ms": None,
                "error": f"Synthesis failed: {cancellation.reason} – {cancellation.error_details}",
            }
    except Exception as e:
        logger.exception("Azure TTS error")
        return {"latency_ms": None, "error": str(e)}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    configured = bool(app.config.get("AZURE_SPEECH_REGION"))
    return render_template("index.html", configured=configured)


@app.route("/audio/<filename>")
def serve_audio(filename):
    safe_name = secure_filename(filename)
    return send_from_directory(app.config["UPLOAD_FOLDER"], safe_name)


@app.route("/api/compare", methods=["POST"])
def api_compare():
    """Run STS (Streaming) vs STT+TTS (Sequential) comparison.

    Each iteration runs both pipelines independently:
      - STS (Streaming): continuous STT with overlapped TTS — TTS begins as
        soon as speech is recognized, reducing total latency.
      - STT+TTS (Sequential): full STT completes first, then TTS starts —
        two discrete, back-to-back API calls.
    """
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    if not app.config.get("AZURE_SPEECH_REGION"):
        return jsonify({"error": "Azure Speech not configured"}), 500

    audio_bytes = audio_file.read()
    voice = request.form.get("voice", "en-US-JennyNeural")
    iterations = min(int(request.form.get("iterations", 1)), 10)

    sts_results = []
    stt_tts_results = []

    for i in range(iterations):
        logger.info("Comparison iteration %d/%d", i + 1, iterations)

        # ---- STS (Streaming — overlapped STT + TTS) ----
        logger.info("Running STS streaming pipeline...")
        sts_r = azure_sts_streaming(audio_bytes, voice)
        sts_entry = {
            "run": i + 1,
            "stt_latency_ms": sts_r.get("stt_latency_ms"),
            "tts_latency_ms": sts_r.get("tts_latency_ms"),
            "total_latency_ms": sts_r.get("total_latency_ms"),
            "transcript": sts_r.get("transcript", ""),
            "audio_url": sts_r.get("audio_url"),
        }
        if sts_r.get("error"):
            sts_entry["error"] = sts_r["error"]
        sts_results.append(sts_entry)

        # ---- STT + TTS (Sequential — back-to-back API calls) ----
        logger.info("Running STT+TTS sequential pipeline...")
        stt_tts_start = time.perf_counter()
        stt_r2 = azure_stt(audio_bytes)
        transcript2 = stt_r2.get("transcript", "")
        stt_tts_entry = {"run": i + 1, "stt_latency_ms": stt_r2.get("latency_ms")}

        if transcript2 and transcript2 != "(no speech recognized)" and not stt_r2.get("error"):
            tts_r2 = azure_tts(transcript2, voice)
            stt_tts_total = round((time.perf_counter() - stt_tts_start) * 1000)
            stt_tts_entry.update({
                "tts_latency_ms": tts_r2.get("latency_ms"),
                "total_latency_ms": stt_tts_total,
                "transcript": transcript2,
                "audio_url": tts_r2.get("audio_url"),
            })
        else:
            stt_tts_total = round((time.perf_counter() - stt_tts_start) * 1000)
            stt_tts_entry.update({
                "tts_latency_ms": None,
                "total_latency_ms": stt_tts_total,
                "transcript": transcript2,
                "error": stt_r2.get("error", "No speech recognized"),
            })
        stt_tts_results.append(stt_tts_entry)

    # Compute summaries
    def _stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return {"min_ms": None, "max_ms": None, "avg_ms": None}
        return {"min_ms": min(vals), "max_ms": max(vals), "avg_ms": round(sum(vals) / len(vals))}

    return jsonify({
        "sts": {
            "results": sts_results,
            "summary": {
                "total": _stats([r["total_latency_ms"] for r in sts_results if not r.get("error")]),
                "stt": _stats([r.get("stt_latency_ms") for r in sts_results]),
                "tts": _stats([r.get("tts_latency_ms") for r in sts_results]),
            },
        },
        "stt_tts": {
            "results": stt_tts_results,
            "summary": {
                "total": _stats([r["total_latency_ms"] for r in stt_tts_results if not r.get("error")]),
                "stt": _stats([r.get("stt_latency_ms") for r in stt_tts_results]),
                "tts": _stats([r.get("tts_latency_ms") for r in stt_tts_results]),
            },
        },
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
