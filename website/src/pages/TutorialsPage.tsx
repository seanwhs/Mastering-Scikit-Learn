import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ChevronRight, FileText } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadManifest } from "@/lib/content";

export default function TutorialsPage() {
  const [tutorials, setTutorials] = useState<{ id: string; part: number; title: string }[]>([]);
  const [error, setError] = useState(false);

  useEffect(() => {
    loadManifest()
      .then((m) => setTutorials(m.tutorials.slice().sort((a, b) => a.part - b.part)))
      .catch(() => setError(true));
  }, []);

  if (error) return <p className="py-20 text-center text-rose-600">Could not load the tutorial manifest.</p>;
  if (!tutorials.length) return <p className="py-20 text-center text-muted">Loading tutorials...</p>;

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <header className="rounded-xl border border-border bg-card p-6">
        <Badge variant="cyan" className="mb-3">Engineering Tutorial Series</Badge>
        <h1 className="text-2xl font-bold">Build AttritionGuard from an empty folder</h1>
        <p className="mt-2 text-sm text-muted">
          Eleven standalone parts, each following the same rhythm -{" "}
          <strong>The Target, The Concept, The Implementation, The Verification</strong>{" "}
          - with complete code, expected output and troubleshooting tables. The
          series closes with a Deep Dive & Reference section per part.
        </p>
        <div className="mt-3 flex flex-wrap gap-2 text-xs text-muted">
          <span className="rounded-full bg-muted2 px-2.5 py-1">Python 3.12</span>
          <span className="rounded-full bg-muted2 px-2.5 py-1">scikit-learn 1.5</span>
          <span className="rounded-full bg-muted2 px-2.5 py-1">pandas 2.2</span>
          <span className="rounded-full bg-muted2 px-2.5 py-1">FastAPI</span>
          <span className="rounded-full bg-muted2 px-2.5 py-1">pytest</span>
          <span className="rounded-full bg-muted2 px-2.5 py-1">Docker</span>
        </div>
      </header>

      <ol className="space-y-2">
        {tutorials.map((t) => (
          <li key={t.id}>
            <Link
              to={`/tutorials/${t.id}`}
              className="group flex items-center gap-4 rounded-xl border border-border bg-card px-4 py-3 transition-all hover:border-teal-300 hover:shadow-sm"
            >
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-teal-50 font-mono text-sm font-bold text-teal-800">
                {String(t.part).padStart(2, "0")}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block truncate font-medium text-slate-800 group-hover:text-teal-800">
                  {t.title}
                </span>
                <span className="text-xs text-muted">part-{String(t.part).padStart(2, "0")} - standalone Markdown</span>
              </span>
              <ChevronRight className="h-4 w-4 shrink-0 text-muted transition-transform group-hover:translate-x-0.5" />
            </Link>
          </li>
        ))}
      </ol>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">How to work through a part</CardTitle>
          <CardDescription>
            Read the Target, absorb the Concept (especially the analogy), type
            the Implementation (the "why" comments are the content), then run
            the Verification and compare output line by line. Commit after each
            part - the git diff tells the story of the system.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <p className="flex items-center gap-2 text-sm text-muted">
            <FileText className="h-4 w-4 text-cyan-700" />
            Prefer print? Every part is a standalone .md file in the repository's{" "}
            <code className="rounded bg-muted2 px-1 py-0.5">tutorials/</code> folder.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
