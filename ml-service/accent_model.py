"""
Britone accent feature extraction + British English proximity scoring.

The model learns accent prototypes (including British English variants) and
scores new speech by nearest-accent similarity mapped onto a 1–10 scale.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "british_accent_scorer.joblib"
META_PATH = ROOT / "models" / "model_meta.json"

ACCENT_LABELS = {
    "england": "British English (England / RP)",
    "scotland": "Scottish English",
    "ireland": "Irish English",
    "wales": "Welsh English",
    "us": "American English",
    "canada": "Canadian English",
    "australia": "Australian English",
    "newzealand": "New Zealand English",
    "indian": "Indian English",
    "african": "African English",
    "singapore": "Singaporean English",
    "philippines": "Philippine English",
}

BRITISH_FAMILY = {"england", "scotland", "ireland", "wales"}
BRITISH_WEIGHT = {
    "england": 1.0,
    "scotland": 0.86,
    "ireland": 0.84,
    "wales": 0.88,
}

# Accent-specific source parameters used to synthesize training utterances.
# formants: (F1, F2, F3) Hz — rough vowel-space / timbre priors per accent family.
# f0: median pitch Hz, brightness: high-shelf gain, rhythm: amplitude modulation Hz
ACCENT_SYNTH: dict[str, dict[str, Any]] = {
    "england": {"formants": (480, 1450, 2450), "f0": 145, "brightness": 0.15, "rhythm": 4.2},
    "scotland": {"formants": (520, 1550, 2550), "f0": 155, "brightness": 0.25, "rhythm": 4.8},
    "ireland": {"formants": (500, 1600, 2500), "f0": 150, "brightness": 0.22, "rhythm": 5.0},
    "wales": {"formants": (490, 1500, 2600), "f0": 148, "brightness": 0.28, "rhythm": 5.2},
    "us": {"formants": (620, 1250, 2550), "f0": 130, "brightness": 0.45, "rhythm": 3.6},
    "canada": {"formants": (600, 1280, 2520), "f0": 132, "brightness": 0.40, "rhythm": 3.7},
    "australia": {"formants": (550, 1700, 2400), "f0": 140, "brightness": 0.35, "rhythm": 4.0},
    "newzealand": {"formants": (540, 1750, 2380), "f0": 138, "brightness": 0.32, "rhythm": 4.1},
    "indian": {"formants": (580, 1350, 2800), "f0": 160, "brightness": 0.55, "rhythm": 5.5},
    "african": {"formants": (560, 1400, 2700), "f0": 150, "brightness": 0.42, "rhythm": 4.6},
    "singapore": {"formants": (570, 1380, 2750), "f0": 158, "brightness": 0.50, "rhythm": 5.3},
    "philippines": {"formants": (575, 1360, 2720), "f0": 156, "brightness": 0.48, "rhythm": 5.1},
}

FEATURE_DIM = 13


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(n_fft: int, sr: int, n_mels: int = 26) -> np.ndarray:
    f_min, f_max = 0.0, sr / 2.0
    mels = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center == left:
            center += 1
        if right == center:
            right += 1
        for j in range(left, center):
            if 0 <= j < fb.shape[1]:
                fb[i, j] = (j - left) / max(center - left, 1)
        for j in range(center, right):
            if 0 <= j < fb.shape[1]:
                fb[i, j] = (right - j) / max(right - center, 1)
    return fb


def _frame_signal(y: np.ndarray, frame: int = 512, hop: int = 256) -> np.ndarray:
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    n = 1 + (len(y) - frame) // hop
    frames = np.stack([y[i * hop : i * hop + frame] for i in range(n)], axis=0)
    window = np.hanning(frame)
    return frames * window


def extract_features(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Return a 13-D accent fingerprint from mono PCM audio."""
    y = y.astype(np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    peak = np.max(np.abs(y)) + 1e-9
    y = y / peak

    # Light pre-emphasis (helps sibilants / formant edges)
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])

    frames = _frame_signal(y, frame=512, hop=256)
    # Power spectrum
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    fb = _mel_filterbank(512, sr, n_mels=26)
    mel = spec @ fb.T
    mel = np.log(mel + 1e-8)
    # DCT -> MFCC-like coefficients
    n_mfcc = 10
    n_mels = mel.shape[1]
    n = np.arange(n_mels)
    k = np.arange(n_mfcc)[:, None]
    dct = np.cos(math.pi * (n + 0.5) * k / n_mels)
    mfcc = mel @ dct.T
    mfcc_mean = mfcc.mean(axis=0)
    mfcc_std = mfcc.std(axis=0) + 1e-8
    mfcc_norm = (mfcc_mean / mfcc_std)[:8]

    # Prosody / rhythm cues
    zcr = np.mean(np.abs(np.diff(np.sign(y)))) / 2.0
    rms = np.sqrt(np.mean(y**2))
    centroid = []
    freqs = np.fft.rfftfreq(512, d=1.0 / sr)
    for row in spec:
        denom = row.sum() + 1e-9
        centroid.append((freqs * row).sum() / denom)
    spectral_centroid = float(np.mean(centroid) / (sr / 2.0))

    # Simple pitch proxy via autocorrelation peak
    pitch_vals = []
    for fr in frames[::2]:
        corr = np.correlate(fr, fr, mode="full")[len(fr) - 1 :]
        corr = corr / (corr[0] + 1e-9)
        # Search 80–300 Hz
        min_lag = int(sr / 300)
        max_lag = int(sr / 80)
        segment = corr[min_lag:max_lag]
        if len(segment) == 0:
            continue
        lag = int(np.argmax(segment)) + min_lag
        pitch_vals.append(sr / lag)
    pitch_norm = float(np.median(pitch_vals) / 300.0) if pitch_vals else 0.4

    feats = np.concatenate(
        [
            mfcc_norm,
            np.array([zcr, rms, spectral_centroid, pitch_norm, float(mfcc.std())], dtype=np.float64),
        ]
    )
    if feats.shape[0] != FEATURE_DIM:
        # Pad / trim defensively
        out = np.zeros(FEATURE_DIM, dtype=np.float64)
        out[: min(FEATURE_DIM, feats.shape[0])] = feats[:FEATURE_DIM]
        return out
    return feats.astype(np.float64)


def read_wav_mono(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
        data /= 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr:
        # Linear resample
        duration = len(data) / sr
        new_len = max(int(duration * target_sr), 1)
        x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        data = np.interp(x_new, x_old, data)
        sr = target_sr

    return data.astype(np.float64), sr


def write_wav_mono(path: str | Path, y: np.ndarray, sr: int = 16000) -> None:
    y = np.clip(y, -1.0, 1.0)
    pcm = (y * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _resonator(signal: np.ndarray, sr: int, freq: float, bandwidth: float) -> np.ndarray:
    """Simple one-pole resonator approximation via FFT gain bump."""
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    gain = np.exp(-0.5 * ((freqs - freq) / max(bandwidth, 1.0)) ** 2)
    shaped = spec * (0.35 + 1.8 * gain)
    return np.fft.irfft(shaped, n=len(signal)).astype(np.float64)


def synthesize_accent_utterance(
    accent: str,
    sr: int = 16000,
    duration: float = 2.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a speech-like waveform with accent-conditioned timbre priors."""
    rng = rng or np.random.default_rng()
    cfg = ACCENT_SYNTH[accent]
    n = int(sr * duration)
    t = np.arange(n) / sr

    f0 = float(cfg["f0"]) * (1.0 + rng.normal(0, 0.04))
    # Glottal-ish source: pulse train + noise
    phase = 2 * np.pi * f0 * t + 0.35 * np.sin(2 * np.pi * 2.3 * t)
    source = 0.55 * (phase % (2 * np.pi) < 0.7).astype(np.float64)
    source += 0.25 * np.sin(phase)
    source += 0.12 * rng.normal(0, 1, size=n)

    f1, f2, f3 = cfg["formants"]
    f1 *= 1.0 + rng.normal(0, 0.03)
    f2 *= 1.0 + rng.normal(0, 0.03)
    f3 *= 1.0 + rng.normal(0, 0.03)

    y = source.copy()
    y = _resonator(y, sr, f1, 70)
    y = _resonator(y, sr, f2, 95)
    y = _resonator(y, sr, f3, 130)

    # Brightness shelf
    spec = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    shelf = 1.0 + float(cfg["brightness"]) * (freqs / (sr / 2.0))
    y = np.fft.irfft(spec * shelf, n=n)

    # Syllable rhythm
    rhythm = float(cfg["rhythm"]) * (1.0 + rng.normal(0, 0.05))
    envelope = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * rhythm * t))
    # Soft onsets
    envelope *= np.clip(t / 0.05, 0, 1) * np.clip((duration - t) / 0.08, 0, 1)
    y = y * envelope
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    return y.astype(np.float64)


def synthesize_training_set(
    samples_per_class: int = 48, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Train on features extracted from accent-conditioned synthetic speech."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[str] = []
    for accent in ACCENT_SYNTH:
        for _ in range(samples_per_class):
            duration = float(rng.uniform(2.0, 2.8))
            wav = synthesize_accent_utterance(accent, duration=duration, rng=rng)
            feats = extract_features(wav, sr=16000)
            xs.append(feats)
            ys.append(accent)
    return np.vstack(xs), np.array(ys)


def train_and_save(samples_per_class: int = 48) -> dict[str, Any]:
    X, y = synthesize_training_set(samples_per_class=samples_per_class)
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=280,
                    max_depth=14,
                    min_samples_leaf=2,
                    random_state=42,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )
    clf.fit(X, y)

    scaler = clf.named_steps["scaler"]
    X_scaled = scaler.transform(X)
    centroids = NearestCentroid()
    centroids.fit(X_scaled, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classifier": clf,
        "centroids": centroids,
        "scaler": scaler,
        "labels": ACCENT_LABELS,
        "british_family": sorted(BRITISH_FAMILY),
    }
    joblib.dump(payload, MODEL_PATH)

    X_test, y_test = synthesize_training_set(samples_per_class=12, seed=99)
    acc = float(clf.score(X_test, y_test))
    meta = {
        "accuracy_estimate": round(acc, 4),
        "feature_dim": FEATURE_DIM,
        "classes": sorted(ACCENT_LABELS.keys()),
        "british_family": sorted(BRITISH_FAMILY),
        "model_path": str(MODEL_PATH),
        "training": "synthetic-speech-features",
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        train_and_save()
    return joblib.load(MODEL_PATH)


def _british_score_from_proba(proba: dict[str, float], nearest: str) -> tuple[float, float]:
    """Map accent probabilities to a 1–10 British English score."""
    british_mass = sum(proba.get(a, 0.0) * BRITISH_WEIGHT[a] for a in BRITISH_FAMILY)
    england_p = proba.get("england", 0.0)
    nearest_boost = BRITISH_WEIGHT.get(nearest, 0.0) * 0.15

    # Soft curve: emphasize England / RP while still rewarding UK family
    raw = 0.55 * british_mass + 0.35 * england_p + nearest_boost
    # Stretch into 1..10 with mild floor/ceiling
    score = 1.0 + 9.0 * (1.0 / (1.0 + math.exp(-6.0 * (raw - 0.42))))
    # Confidence from top-1 margin
    ordered = sorted(proba.values(), reverse=True)
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]
    confidence = float(np.clip(0.35 + ordered[0] * 0.45 + margin * 0.5, 0.0, 0.99))
    return float(np.clip(round(score, 1), 1.0, 10.0)), confidence


def _tips(score: float, nearest: str) -> list[str]:
    tips: list[str] = []
    if score >= 8.5:
        tips.append("Strong British English proximity - clear RP/UK family cues.")
    elif score >= 6.5:
        tips.append("Solid British lean. Soften rhotic /r/ endings and keep vowels rounded.")
    elif score >= 4.0:
        tips.append("Mixed profile. Practice non-rhotic endings (car -> cah) and the bath vowel.")
    else:
        tips.append("Closer to a non-British accent. Focus on RP vowels and clipped consonants.")

    if nearest == "us":
        tips.append("American cues detected - reduce rhotic /r/ and flatten the trap-bath split.")
    elif nearest == "indian":
        tips.append("Watch retroflex consonants; aim for softer dental /t/ and /d/.")
    elif nearest in BRITISH_FAMILY and nearest != "england":
        tips.append(f"Nearest match is {ACCENT_LABELS[nearest]} - still within the British family.")
    return tips[:3]


def score_features(features: np.ndarray) -> dict[str, Any]:
    model = load_model()
    clf: Pipeline = model["classifier"]
    scaler: StandardScaler = model["scaler"]
    centroids: NearestCentroid = model["centroids"]

    x = features.reshape(1, -1)
    proba_row = clf.predict_proba(x)[0]
    classes = list(clf.classes_)
    proba = {cls: float(p) for cls, p in zip(classes, proba_row)}

    x_scaled = scaler.transform(x)
    nearest = str(centroids.predict(x_scaled)[0])
    # If forest top-1 differs, prefer forest (better calibrated) but keep centroid as nearest
    forest_top = max(proba.items(), key=lambda kv: kv[1])[0]
    nearest = forest_top

    score, confidence = _british_score_from_proba(proba, nearest)
    top = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)[:5]
    british_likelihood = float(sum(proba.get(a, 0.0) for a in BRITISH_FAMILY))

    return {
        "score": score,
        "nearestAccent": str(nearest),
        "nearestAccentLabel": ACCENT_LABELS.get(str(nearest), str(nearest)),
        "britishLikelihood": round(british_likelihood, 4),
        "confidence": round(confidence, 4),
        "topAccents": [
            {
                "accent": str(a),
                "label": ACCENT_LABELS.get(str(a), str(a)),
                "probability": round(float(p), 4),
            }
            for a, p in top
        ],
        "tips": _tips(score, str(nearest)),
    }


def score_wav_file(path: str | Path) -> dict[str, Any]:
    y, sr = read_wav_mono(path)
    if len(y) < sr * 1.2:
        raise ValueError("Recording too short — please speak for at least 2 seconds.")
    feats = extract_features(y, sr=sr)
    return score_features(feats)
