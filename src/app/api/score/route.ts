import { NextResponse } from "next/server";
import { getSession } from "@/lib/auth";
import { scoreAccentFromBuffer } from "@/lib/score-audio";

export const runtime = "nodejs";

export async function POST(request: Request) {
  const user = await getSession();
  if (!user) {
    return NextResponse.json({ error: "Please sign in first." }, { status: 401 });
  }

  try {
    const form = await request.formData();
    const file = form.get("audio");
    if (!(file instanceof File)) {
      return NextResponse.json({ error: "Audio file is required." }, { status: 400 });
    }

    if (file.size < 2000) {
      return NextResponse.json(
        { error: "Recording is too short. Speak for at least 3–5 seconds." },
        { status: 400 },
      );
    }

    if (file.size > 12 * 1024 * 1024) {
      return NextResponse.json(
        { error: "Recording is too large. Keep clips under ~30 seconds." },
        { status: 400 },
      );
    }

    const buffer = Buffer.from(await file.arrayBuffer());
    const result = await scoreAccentFromBuffer(buffer, file.name || "recording.wav");
    return NextResponse.json({ ...result, userId: user.id });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Accent scoring failed.";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
