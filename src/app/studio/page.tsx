import { redirect } from "next/navigation";
import { StudioRecorder } from "@/components/StudioRecorder";
import { getSession } from "@/lib/auth";

export default async function StudioPage() {
  const session = await getSession();
  if (!session) redirect("/");

  return (
    <main className="studio-page">
      <StudioRecorder userName={session.name} />
    </main>
  );
}
