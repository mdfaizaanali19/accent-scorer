import { redirect } from "next/navigation";
import { AuthPanel } from "@/components/AuthPanel";
import { getSession } from "@/lib/auth";

export default async function HomePage() {
  const session = await getSession();
  if (session) redirect("/studio");

  return (
    <main className="landing">
      <section className="landing-visual" aria-label="Britone brand">
        <p className="brand-meta">British English proximity</p>
        <div>
          <h1 className="brand-mark">Britone</h1>
          <p className="brand-line">
            Sign in, speak a short line, and see how close your voice sits to
            British English — scored from 1 to 10 by nearest-accent matching.
          </p>
        </div>
        <p className="brand-meta">Mic unlocks after login</p>
      </section>
      <section className="landing-auth">
        <AuthPanel />
      </section>
    </main>
  );
}
