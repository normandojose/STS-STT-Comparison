# Azure STT / TTS / STS Latency Comparison

A web-based tool to benchmark and compare **Speech-to-Text (STT)**, **Text-to-Speech (TTS)**, and **Speech-to-Speech (STS)** latency using **Azure Speech Services**. Built to help evaluate Voice AI latency when deciding between STT, TTS, or full STS pipelines.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![Azure](https://img.shields.io/badge/Azure-Speech%20Services-0078d4)

## What It Measures

| Mode | Pipeline | What It Answers |
|------|----------|-----------------|
| **STT** | Audio → Text | How fast does Azure transcribe speech? |
| **TTS** | Text → Audio | How fast does Azure synthesize speech? |
| **STS** | Audio → Text → Audio | What's the full Voice AI round-trip latency? |

## Quick Start

### 1. Install dependencies

```bash
cd STS-STT-Comparison
pip install -r requirements.txt
```

### 2. Configure Azure credentials

```bash
cp .env.example .env
```

Edit `.env` with your Azure Speech Service key and region:

```
AZURE_SPEECH_KEY=your_key_here
AZURE_SPEECH_REGION=eastus
```

### 3. Run the app

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

## Usage

### STT Benchmark
1. Record audio via microphone or upload an audio file
2. Set number of iterations (1–10) for statistical accuracy
3. Click **Run STT Benchmark**
4. View per-run latency chart, min/avg/max summary, and transcripts

### TTS Benchmark
1. Enter text (or use Short/Medium/Long presets)
2. Choose a voice (Jenny, Guy, Aria, Davis, Sara)
3. Set iterations and click **Run TTS Benchmark**
4. View latency chart, audio sizes, and play back each result

### STS Benchmark (Speech-to-Speech)
1. Record or upload audio
2. Choose a TTS voice for the response
3. Click **Run STS Benchmark**
4. View the full pipeline breakdown: STT latency + TTS latency = Total latency
5. Play back the generated response audio

### Compare All
Switch to the **Compare All** tab to see a side-by-side horizontal bar chart of average STT vs TTS vs STS latency from your most recent runs.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────────┐
│  Browser UI  │────▶│  Flask API   │────▶│  Azure Speech Service │
│  (Chart.js)  │◀────│  (Python)    │◀────│  (STT / TTS)         │
└─────────────┘     └──────────────┘     └──────────────────────┘
```

- **Frontend**: Single-page HTML with vanilla JS and Chart.js for visualization
- **Backend**: Flask app calling Azure Speech SDK, measuring per-call latency with `time.perf_counter()`
- **STS mode**: Chains STT → TTS, measuring each step individually plus total end-to-end time

## Notes

- Latency measurements include full round-trip time (API call + data transfer), reflecting real-world usage
- Each benchmark supports 1–10 iterations to get min/avg/max statistics
- STS mode shows a stacked bar chart so you can see exactly where time is spent (STT vs TTS)
- Results vary by Azure region, network conditions, audio length, and voice — run multiple iterations for reliable numbers
- Text input for TTS is capped at 1,000 characters

## Project Structure

```
├── app.py              # Flask backend with Azure STT/TTS/STS benchmarks
├── config.py           # Configuration (Azure key + region)
├── requirements.txt    # Python dependencies
├── .env.example        # Template for Azure credentials
├── templates/
│   └── index.html      # Frontend UI
├── uploads/            # Temporary audio files (auto-created)
└── README.md
```
