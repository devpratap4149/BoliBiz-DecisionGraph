import { Mic, Languages, ShieldCheck, ArrowRight } from "lucide-react";
import { useEffect, useState } from "react";
import { checkBackend } from "./services/api";

function App() {
  const [backendStatus, setBackendStatus] = useState("Checking...");

useEffect(() => {
  checkBackend()
    .then(() => setBackendStatus("Connected"))
    .catch(() => setBackendStatus("Disconnected"));
}, []);
  return (
    <div className="min-h-screen bg-slate-950 text-white">
      <nav className="flex items-center justify-between px-8 py-5 border-b border-slate-800">
        <h1 className="text-2xl font-bold text-blue-400">
          BoliBiz
        </h1>

        <span className="text-sm text-slate-400">
          AI for Every Business
        </span>
      </nav>

      <main className="max-w-5xl mx-auto px-6 py-20 text-center">
        
        <p className="mt-4 text-sm text-green-400">
          Backend: {backendStatus}
        </p>

        <div className="inline-flex items-center gap-2 rounded-full bg-blue-500/10 px-4 py-2 text-blue-300 mb-8">
          <Languages size={18} />
          Hindi · Hinglish · English
        </div>

        <h2 className="text-5xl md:text-6xl font-bold leading-tight">
          Government processes,
          <span className="text-blue-400"> made simpler.</span>
        </h2>

        <p className="mt-6 text-lg text-slate-400 max-w-2xl mx-auto">
          A voice-first AI navigator helping Indian MSMEs
          understand requirements, check readiness and
          take their next step with confidence.
        </p>

        <button className="mt-10 inline-flex items-center gap-3 rounded-xl bg-blue-600 px-8 py-4 font-semibold hover:bg-blue-500">
          <Mic size={21} />
          Talk to BoliBiz
          <ArrowRight size={18} />
        </button>

        <div className="grid md:grid-cols-3 gap-6 mt-20 text-left">
          <Feature
            icon={<Mic />}
            title="Speak Naturally"
            description="Use Hindi, Hinglish or English to explain your business."
          />

          <Feature
            icon={<ShieldCheck />}
            title="Evidence-backed Decisions"
            description="Understand requirements through traceable rules and official sources."
          />

          <Feature
            icon={<ArrowRight />}
            title="Know Your Next Step"
            description="Get a readiness checklist or human escalation when needed."
          />
        </div>
      </main>
    </div>
  );
}

function Feature({
  icon,
  title,
  description,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
      <div className="text-blue-400 mb-4">{icon}</div>
      <h3 className="text-lg font-semibold">{title}</h3>
      <p className="mt-2 text-sm leading-6 text-slate-400">
        {description}
      </p>
    </div>
  );
}

export default App;