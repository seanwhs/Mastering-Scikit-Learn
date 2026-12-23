import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, ChevronLeft } from "lucide-react";
import { Button } from "@/components/ui/button";
import Markdown from "@/components/Markdown";
import { fetchTutorial, loadManifest, tutorialDir } from "@/lib/content";

interface TutorialMetaLite {
  id: string;
  part: number;
  title: string;
}

export default function TutorialPage() {
  const { slug = "" } = useParams();
  const [tutorials, setTutorials] = useState<TutorialMetaLite[] | null>(null);
  const [md, setMd] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadManifest()
      .then((m) => setTutorials(m.tutorials.slice().sort((a, b) => a.part - b.part)))
      .catch(() => setError("Could not load the tutorial manifest."));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setMd(null);
    setError(null);
    fetchTutorial(slug)
      .then((text) => {
        if (!cancelled) setMd(text);
      })
      .catch(() => {
        if (!cancelled) setError("Could not load this tutorial part.");
      });
    window.scrollTo({ top: 0 });
    return () => {
      cancelled = true;
    };
  }, [slug]);

  const current = useMemo(
    () => tutorials?.find((t) => t.id === slug) ?? null,
    [tutorials, slug]
  );
  const idx = current && tutorials ? tutorials.findIndex((t) => t.id === current.id) : -1;
  const prev = tutorials && idx > 0 ? tutorials[idx - 1] : null;
  const next = tutorials && idx >= 0 && idx < tutorials.length - 1 ? tutorials[idx + 1] : null;

  if (error) {
    return (
      <div className="mx-auto max-w-xl py-16 text-center">
        <p className="text-rose-600">{error}</p>
        <Button className="mt-4" variant="outline" asChild>
          <Link to="/tutorials"><ArrowLeft className="h-4 w-4" /> All tutorials</Link>
        </Button>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl">
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Button variant="ghost" size="sm" asChild>
          <Link to="/tutorials"><ChevronLeft className="h-4 w-4" /> All tutorials</Link>
        </Button>
        {current && (
          <span className="text-sm text-muted">
            Part {String(current.part).padStart(2, "0")} of {tutorials?.length}
          </span>
        )}
      </div>

      <article className="rounded-xl border border-border bg-card px-5 py-6 sm:px-8 sm:py-8">
        {!md ? (
          <p className="py-16 text-center text-muted">Loading part...</p>
        ) : (
          <Markdown source={md} baseDir={tutorialDir()} persistenceKey={`tutorial:${slug}`} />
        )}
      </article>

      <div className="mt-6 flex items-center justify-between gap-3">
        {prev ? (
          <Button variant="outline" size="sm" asChild>
            <Link to={`/tutorials/${prev.id}`}><ArrowLeft className="h-4 w-4" /> Part {String(prev.part).padStart(2, "0")}</Link>
          </Button>
        ) : <span />}
        {next ? (
          <Button size="sm" asChild>
            <Link to={`/tutorials/${next.id}`}>Part {String(next.part).padStart(2, "0")} <ArrowRight className="h-4 w-4" /></Link>
          </Button>
        ) : (
          <Button variant="secondary" size="sm" asChild>
            <Link to="/book/companion-workbook">Try the labs <ArrowRight className="h-4 w-4" /></Link>
          </Button>
        )}
      </div>
    </div>
  );
}
