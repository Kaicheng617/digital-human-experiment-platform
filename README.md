# Real-Time Digital Human Experiment Platform

## Overview

This repository contains a real-time digital human experiment platform developed for a human-computer interaction study on multimodal response configurations in digital human interaction.

The platform supports live interaction with a digital human through typed or spoken input. It integrates large language model response generation, neural text-to-speech, viseme-based lip-sync, audio-driven gesture generation, browser-based avatar rendering, experiment condition control, and local interaction logging.

The system is designed as a research prototype rather than a production-ready digital human application.

## System Architecture

The platform consists of three main components.

### 1. Browser Frontend

File: `index.html`

The frontend renders the digital human avatar in the browser and provides the user-facing interaction interface. It handles text input, speech input, experiment mode selection, streamed response handling, audio playback, lip-sync control, facial-expression control, and gesture playback.

The frontend loads the avatar model from:

```text
models/avatar.glb
```

### 2. Node.js Experiment Server

File: `server.js`

The Node.js backend coordinates the main interaction pipeline. It handles response generation, speech synthesis, viseme extraction, experiment condition switching, participant log creation, and communication with the Python gesture-generation service.

The Node.js server runs at:

```text
http://localhost:3005
```

### 3. Python Gesture Service

File: `main.py`

The Python service provides audio-driven gesture generation. It receives synthesized speech audio from the Node.js backend and returns frame-level gesture data generated through the EMAGE/PantoMatrix audio-to-gesture pipeline.

The Python gesture service runs at:

```text
http://localhost:8000
```

## Project Structure

```text
digital-human-experiment/
│
├── index.html
├── server.js
├── main.py
├── package.json
├── package-lock.json
├── requirements.txt
├── .env.example
├── .gitignore
├── README.txt
│
├── models/
│   └── avatar.glb
│
└── PantoMatrix-main/
    ├── README.md
    ├── requirements.txt
    ├── pre-requirements.txt
    │
    ├── configs/
    ├── emage_utils/
    └── models/
```

## Core Files

### `index.html`

This file implements the browser-based digital human interface.

It is responsible for:

- rendering the digital human avatar with Three.js;
- receiving typed input from the text box;
- receiving spoken input through browser speech recognition;
- switching between experiment modes;
- receiving streamed model responses from the backend;
- sending response text to the text-to-speech pipeline;
- playing synthesized speech audio;
- applying Azure viseme data for lip-sync;
- applying facial-expression tags;
- rendering audio-driven gesture frames returned by the Python service;
- switching between debug mode and experiment mode.

### `server.js`

This file implements the main Node.js experiment server.

It provides the following API endpoints:

- `/api/qwen-stream`: streams responses from Qwen/DashScope according to the selected experiment mode;
- `/api/tts`: synthesizes speech using Azure Neural Text-to-Speech and returns audio plus viseme timing data;
- `/api/init-log`: creates a new participant log folder;
- `/api/set-condition`: updates the current experiment condition;
- `/api/append-log`: saves cleaned interaction transcripts;
- `/api/health`: checks whether the backend server is running.

The server also forwards synthesized speech audio to the Python gesture service and returns the generated gesture frames to the frontend.

### `main.py`

This file implements the Python gesture-generation service.

It provides the following endpoint:

- `/predict_gestures`: receives an uploaded speech audio file and returns generated gesture frames.

The gesture pipeline depends on the EMAGE/PantoMatrix-related code stored under:

```text
PantoMatrix-main/
```

### `models/avatar.glb`

This file is the digital human avatar model loaded by the frontend.

### `.env.example`

This file provides the required environment variable names without exposing real API keys.

### `.gitignore`

This file prevents private keys, dependency folders, logs, cache files, and local development files from being committed to GitHub.

## Prerequisites

### Node.js

Recommended version:

```text
Node.js 18 or later
```

Install Node.js dependencies by running:

```bash
npm install
```

The Node.js dependencies are defined in `package.json`.

### Python

Recommended version:

```text
Python 3.9 or Python 3.10
```

Install Python dependencies by running:

```bash
pip install -r requirements.txt
```

The Python gesture-generation service also depends on the EMAGE/PantoMatrix-related code under `PantoMatrix-main/`.

## Environment Configuration

The system requires API keys for DashScope/Qwen and Azure Speech.

Create a local `.env` file from `.env.example`.

On Windows:

```bash
copy .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

Then fill in the real API values in `.env`:

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
AZURE_SPEECH_KEY=your_azure_speech_key_here
AZURE_SPEECH_REGION=your_azure_speech_region_here
```

The `.env` file must remain local and must not be committed to GitHub.

## Running the System

The platform requires two services to run at the same time:

1. the Python gesture-generation service;
2. the Node.js experiment server.

Open two terminals in the project root directory.

### Terminal 1: Start the Python Gesture Service

Run:

```bash
python main.py
```

Expected result:

```text
The FastAPI gesture service starts on http://localhost:8000
```

This service receives synthesized speech audio and generates audio-driven gesture frames.

### Terminal 2: Start the Node.js Experiment Server

Run:

```bash
npm start
```

Expected result:

```text
The experiment server starts on http://localhost:3005
```

This server handles the frontend, Qwen/DashScope response generation, Azure speech synthesis, viseme extraction, experiment logging, and communication with the Python gesture service.

### Open the Frontend

After both services are running, open the following address in a browser:

```text
http://localhost:3005
```

The digital human interface should load in the browser.

## Interaction Pipeline

After the system is running, the interaction pipeline works as follows:

1. The user enters text or speaks to the digital human.
2. The frontend sends the user input to the Node.js backend.
3. The backend sends the conversation context and selected experiment mode to Qwen/DashScope.
4. Qwen/DashScope streams the response back to the backend and frontend.
5. The backend sends response text to Azure Neural Text-to-Speech.
6. Azure returns synthesized speech audio and viseme timing information.
7. The backend sends the synthesized speech audio to the Python gesture service.
8. The Python service generates audio-driven gesture frames through the EMAGE/PantoMatrix pipeline.
9. The frontend plays the speech audio, applies lip-sync, renders facial expressions, and applies gesture frames to the avatar.
10. The backend saves cleaned interaction transcripts by participant and experiment condition.

## Experiment Modes

The platform supports four prompt-controlled response modes.

### Mode 1: Sincere Supportive

This mode produces a supportive and emotionally positive response style.

### Mode 2: Cold Derogatory

This mode produces a directly negative and dismissive response style.

### Mode 3: Playful Teasing

This mode produces a joking and teasing response style with a relatively positive orientation.

### Mode 4: Covert Passive-Aggressive

This mode produces a superficially positive but covertly undermining response style.

The same avatar, frontend, speech pipeline, lip-sync system, and gesture-generation pipeline are used across all four modes. The experimental manipulation is controlled through mode-specific prompts, tone tags, facial-expression tags, and response-style constraints.

## Logging

The platform supports local participant-level logging.

When a new participant profile is created in the interface, the backend creates a new folder under:

```text
logs/
```

Each experiment condition is saved as a separate text file:

```text
Condition_1.txt
Condition_2.txt
Condition_3.txt
Condition_4.txt
```

The saved logs contain cleaned interaction transcripts. Internal expression, action, and tone tags are removed from the text logs.

The `logs/` directory is excluded from GitHub because it may contain participant data.

## Files Excluded from GitHub

The following files and folders should not be committed:

```text
.env
node_modules/
logs/
transcripts/
recordings/
__pycache__/
*.pyc
*.log
*.key
*.pem
```

Reasons:

- `.env` contains private API keys.
- `node_modules/` can be regenerated with `npm install`.
- `logs/` may contain participant data.
- cache files and local development files are not part of the source code.
- private key files must never be committed.

## Common Commands

Install Node.js dependencies:

```bash
npm install
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Create a local environment file on Windows:

```bash
copy .env.example .env
```

Start the Python gesture service:

```bash
python main.py
```

Start the Node.js experiment server:

```bash
npm start
```

Open the frontend:

```text
http://localhost:3005
```

## Troubleshooting

### The frontend does not load the avatar

Check whether the avatar file exists at:

```text
models/avatar.glb
```

### The backend reports missing API keys

Check whether the `.env` file exists in the project root directory and contains valid values for:

```text
DASHSCOPE_API_KEY
AZURE_SPEECH_KEY
AZURE_SPEECH_REGION
```

### The digital human speaks but does not move

Check whether the Python gesture service is running at:

```text
http://localhost:8000
```

Also check whether `PantoMatrix-main/` exists and contains the required EMAGE/PantoMatrix model code.

### The browser cannot connect to the backend

Check whether the Node.js server is running at:

```text
http://localhost:3005
```

## Research Prototype Notice

This project was developed as a research prototype for a controlled HCI experiment. It is intended to demonstrate the implementation of a real-time digital human interaction pipeline and the experimental control of multimodal response configurations.

It is not intended as a production-ready digital human system.
