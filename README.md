# Britone

Sign in, record your voice, and get a **1–10 British English accent proximity score** based on nearest-accent matching.

## Features

- Email/password login & registration (session cookie)
- Microphone access only after login
- Browser WAV recorder (16 kHz mono)
- Trained scikit-learn accent proximity model (`ml-service`)
- Score + nearest accent + coaching tips

## Setup

### 1. Install Node deps

```bash
cd accent-scorer
npm install
```

### 2. Install Python deps & train the model

```bash
cd ml-service
py -m pip install -r requirements.txt
py train.py
cd ..
```

### 3. Run the web app

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### Optional: FastAPI scorer

```bash
npm run ml:serve
```

The Next.js `/api/score` route will use `http://127.0.0.1:8000` when available, otherwise it runs `ml-service/score_cli.py`.

## How scoring works

1. Audio features (MFCC-like + prosody) are extracted from your recording.
2. A Random Forest classifier (trained on accent prototype distributions for 12 English accents) estimates accent probabilities.
3. The **nearest accent** is the top predicted class.
4. Probabilities for the British family (`england`, `scotland`, `ireland`, `wales`) are mapped to a **1–10** British English score, with extra weight on England / RP.

## Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start Next.js |
| `npm run ml:train` | Retrain the accent model |
| `npm run ml:serve` | Run optional FastAPI scorer |

## Privacy

Audio is scored on your machine via the local Python scorer and is not uploaded to a third-party cloud by default. User accounts are stored in `data/users.json`.
