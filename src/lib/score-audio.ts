import { spawn } from "child_process";
import { promises as fs } from "fs";
import os from "os";
import path from "path";
import { randomUUID } from "crypto";

export type AccentScoreResult = {
  score: number;
  nearestAccent: string;
  nearestAccentLabel: string;
  britishLikelihood: number;
  confidence: number;
  topAccents: Array<{ accent: string; label: string; probability: number }>;
  tips: string[];
};

const ML_DIR = path.join(/* turbopackIgnore: true */ process.cwd(), "ml-service");
const SCORE_SCRIPT = path.join(ML_DIR, "score_cli.py");

function pythonBin() {
  return process.env.PYTHON_BIN || (process.platform === "win32" ? "py" : "python3");
}

export async function scoreAccentFromBuffer(
  audio: Buffer,
  filename: string,
): Promise<AccentScoreResult> {
  const ext = path.extname(filename) || ".wav";
  const tempPath = path.join(os.tmpdir(), `britone-${randomUUID()}${ext}`);

  try {
    await fs.writeFile(tempPath, audio);

    const viaHttp = await tryHttpScore(tempPath);
    if (viaHttp) return viaHttp;

    return await runPythonCli(tempPath);
  } finally {
    await fs.unlink(tempPath).catch(() => undefined);
  }
}

async function tryHttpScore(audioPath: string): Promise<AccentScoreResult | null> {
  const base = process.env.ML_SERVICE_URL || "http://127.0.0.1:8000";
  try {
    const form = new FormData();
    const bytes = await fs.readFile(audioPath);
    const blob = new Blob([bytes], { type: "audio/wav" });
    form.append("file", blob, path.basename(audioPath));

    const res = await fetch(`${base}/score`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(2500),
    });
    if (!res.ok) return null;
    return (await res.json()) as AccentScoreResult;
  } catch {
    return null;
  }
}

function runPythonCli(audioPath: string): Promise<AccentScoreResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(pythonBin(), [SCORE_SCRIPT, audioPath], {
      cwd: ML_DIR,
      env: { ...process.env },
    });

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });

    child.on("error", (err) => {
      reject(
        new Error(
          `Could not start Python scorer (${pythonBin()}). Install Python deps in ml-service. ${err.message}`,
        ),
      );
    });

    child.on("close", (code) => {
      try {
        const parsed = JSON.parse(stdout.trim()) as AccentScoreResult & {
          error?: string;
        };
        if (code !== 0 || parsed.error) {
          reject(
            new Error(
              parsed.error ||
                stderr.trim() ||
                `Accent scoring failed (exit ${code}). Run: npm run ml:train`,
            ),
          );
          return;
        }
        resolve(parsed);
      } catch {
        reject(
          new Error(
            stderr.trim() ||
              `Invalid scorer output: ${stdout.slice(0, 200)}. Run: npm run ml:train`,
          ),
        );
      }
    });
  });
}
