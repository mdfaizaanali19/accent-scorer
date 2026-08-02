"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type ScoreResult = {
  score: number;
  nearestAccent: string;
  nearestAccentLabel: string;
  britishLikelihood: number;
  confidence: number;
  topAccents: Array<{ accent: string; label: string; probability: number }>;
  tips: string[];
};

const PROMPTS = [
  "The weather in London is rather lovely today, though the rain may arrive later.",
  "Would you mind passing the butter? I should like another cup of tea, please.",
  "She bought half a dozen flowers near the market after walking past the castle.",
  "My brother works in the centre of Birmingham, but he travels to Bath each Thursday.",
  "The early train left Waterloo just after eight, and we arrived before noon.",
  "I thought the path through the park was quiet, yet we heard birds in the garden.",
  "Could you ask the receptionist whether the appointment is still available tomorrow?",
  "British comedy often relies on understatement, timing, and a carefully raised eyebrow.",
];

function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function downsample(buffer: Float32Array, fromRate: number, toRate: number) {
  if (fromRate === toRate) return buffer;
  const ratio = fromRate / toRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const start = Math.floor(i * ratio);
    result[i] = buffer[start] ?? 0;
  }
  return result;
}

export function StudioRecorder({ userName }: { userName: string }) {
  const [permission, setPermission] = useState<"unknown" | "granted" | "denied">("unknown");
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [scoring, setScoring] = useState(false);
  const [result, setResult] = useState<ScoreResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [level, setLevel] = useState(0);
  const [promptIndex, setPromptIndex] = useState(0);

  function changePrompt() {
    setPromptIndex((current) => {
      if (PROMPTS.length < 2) return current;
      let next = current;
      while (next === current) {
        next = Math.floor(Math.random() * PROMPTS.length);
      }
      return next;
    });
  }


  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const timerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);

  const cleanupStream = useCallback(() => {
    processorRef.current?.disconnect();
    processorRef.current = null;
    analyserRef.current?.disconnect();
    analyserRef.current = null;
    audioCtxRef.current?.close().catch(() => undefined);
    audioCtxRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      cleanupStream();
      if (timerRef.current) window.clearInterval(timerRef.current);
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [cleanupStream, audioUrl]);

  async function enableMic() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      streamRef.current = stream;
      setPermission("granted");
    } catch {
      setPermission("denied");
      setError("Microphone access was denied. Enable it in your browser settings.");
    }
  }

  function monitorLevels(analyser: AnalyserNode) {
    const data = new Uint8Array(analyser.frequencyBinCount);
    const tick = () => {
      analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      setLevel(Math.min(1, Math.sqrt(sum / data.length) * 4));
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }

  async function startRecording() {
    setError(null);
    setResult(null);
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(null);
    setAudioBlob(null);

    let stream = streamRef.current;
    if (!stream) {
      await enableMic();
      stream = streamRef.current;
      if (!stream) return;
    }

    const ctx = new AudioContext();
    audioCtxRef.current = ctx;
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    analyserRef.current = analyser;

    const processor = ctx.createScriptProcessor(4096, 1, 1);
    processorRef.current = processor;
    chunksRef.current = [];

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      chunksRef.current.push(new Float32Array(input));
    };

    source.connect(analyser);
    source.connect(processor);
    processor.connect(ctx.destination);

    setRecording(true);
    setSeconds(0);
    timerRef.current = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    monitorLevels(analyser);
  }

  function stopRecording() {
    if (!recording) return;
    setRecording(false);
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setLevel(0);

    const ctx = audioCtxRef.current;
    const sampleRate = ctx?.sampleRate ?? 48000;
    processorRef.current?.disconnect();
    analyserRef.current?.disconnect();

    const chunks = chunksRef.current;
    const length = chunks.reduce((n, c) => n + c.length, 0);
    const merged = new Float32Array(length);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const down = downsample(merged, sampleRate, 16000);
    const blob = encodeWav(down, 16000);
    setAudioBlob(blob);
    setAudioUrl(URL.createObjectURL(blob));

    audioCtxRef.current?.close().catch(() => undefined);
    audioCtxRef.current = null;
    processorRef.current = null;
    analyserRef.current = null;
  }

  async function scoreRecording() {
    if (!audioBlob) return;
    setScoring(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append("audio", audioBlob, "recording.wav");
      const res = await fetch("/api/score", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Scoring failed.");
        return;
      }
      setResult(data as ScoreResult);
    } catch {
      setError("Could not reach the scoring service.");
    } finally {
      setScoring(false);
    }
  }

  async function logout() {
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/";
  }

  return (
    <div className="studio">
      <header className="studio-top">
        <div>
          <p className="eyebrow">Recording studio</p>
          <h1>Hello, {userName.split(" ")[0]}</h1>
        </div>
        <button type="button" className="btn-ghost" onClick={logout}>
          Sign out
        </button>
      </header>

      <section className="prompt-block">
        <div className="prompt-header">
          <h2>Read this aloud</h2>
          <button
            type="button"
            className="btn-ghost btn-small"
            onClick={changePrompt}
            disabled={recording}
          >
            Change message
          </button>
        </div>
        <p key={promptIndex} className="prompt-text">
          {PROMPTS[promptIndex]}
        </p>
        <p className="prompt-count">
          Prompt {promptIndex + 1} of {PROMPTS.length}
        </p>
      </section>

      <section className="mic-stage">
        <div
          className={`mic-orb ${recording ? "live" : ""}`}
          style={{ ["--level" as string]: level }}
          aria-hidden
        />
        <div className="mic-actions">
          {permission !== "granted" && (
            <button type="button" className="btn-primary" onClick={enableMic}>
              Allow microphone
            </button>
          )}
          {permission === "granted" && !recording && (
            <button type="button" className="btn-primary" onClick={startRecording}>
              Start recording
            </button>
          )}
          {recording && (
            <button type="button" className="btn-danger" onClick={stopRecording}>
              Stop · {seconds}s
            </button>
          )}
        </div>
        <p className="mic-hint">
          {permission === "granted"
            ? "Speak clearly for 4–8 seconds for the best score."
            : "Grant microphone access to begin accent analysis."}
        </p>
      </section>

      {audioUrl && (
        <section className="playback">
          <audio controls src={audioUrl} />
          <button
            type="button"
            className="btn-primary"
            onClick={scoreRecording}
            disabled={scoring}
          >
            {scoring ? "Scoring accent…" : "Score British accent"}
          </button>
        </section>
      )}

      {error && <p className="form-error center">{error}</p>}

      {result && (
        <section className="score-panel">
          <div className="score-hero">
            <p className="eyebrow">British English score</p>
            <p className="score-number">{result.score.toFixed(1)}</p>
            <p className="score-scale">out of 10</p>
          </div>
          <div className="score-meta">
            <div>
              <h3>Nearest accent</h3>
              <p>{result.nearestAccentLabel}</p>
            </div>
            <div>
              <h3>British likelihood</h3>
              <p>{Math.round(result.britishLikelihood * 100)}%</p>
            </div>
            <div>
              <h3>Confidence</h3>
              <p>{Math.round(result.confidence * 100)}%</p>
            </div>
          </div>
          <div className="top-accents">
            <h3>Closest matches</h3>
            <ul>
              {result.topAccents.map((a) => (
                <li key={a.accent}>
                  <span>{a.label}</span>
                  <span>{Math.round(a.probability * 100)}%</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="tips">
            <h3>Coaching notes</h3>
            <ul>
              {result.tips.map((t) => (
                <li key={t}>{t}</li>
              ))}
            </ul>
          </div>
        </section>
      )}
    </div>
  );
}
