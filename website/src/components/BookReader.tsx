import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowLeft, ArrowRight, ChevronLeft, Download, List, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import Markdown from "@/components/Markdown";
import { bookDir, fetchMarkdown, loadManifest, type BookMeta, type ChapterMeta } from "@/lib/content";
import { cn } from "@/lib/utils";

interface Loaded {
  book: BookMeta;
  chapter: ChapterMeta;
  md: string;
}

export default function BookReader({ bookId, chapterId }: { bookId: string; chapterId?: string }) {
  const [manifest, setManifest] = useState<BookMeta[] | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [navOpen, setNavOpen] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    loadManifest()
      .then((m) => setManifest(m.books))
      .catch(() => setError("Could not load the book manifest. Is the site seeded?"));
  }, []);

  const book = useMemo(
    () => manifest?.find((b) => b.id === bookId) ?? null,
    [manifest, bookId]
  );

  const chapter = useMemo(() => {
    if (!book) return null;
    if (chapterId) {
      const found = book.chapters.find((c) => c.id === chapterId);
      if (found) return found;
    }
    return book.chapters[0] ?? null;
  }, [book, chapterId]);

  useEffect(() => {
    if (!book || !chapter) return;
    let cancelled = false;
    setLoaded(null);
    setError(null);
    fetchMarkdown(book.id, chapter)
      .then((md) => {
        if (!cancelled) setLoaded({ book, chapter, md });
      })
      .catch(() => {
        if (!cancelled) setError("Could not load this chapter.");
      });
    window.scrollTo({ top: 0 });
    return () => {
      cancelled = true;
    };
  }, [book, chapter]);

  if (error) {
    return (
      <div className="mx-auto max-w-xl py-16 text-center">
        <p className="text-rose-600">{error}</p>
        <Button className="mt-4" variant="outline" asChild>
          <Link to="/library"><ArrowLeft className="h-4 w-4" /> Back to the Learning Hub</Link>
        </Button>
      </div>
    );
  }

  if (!book || !chapter) {
    return <div className="py-24 text-center text-muted">Loading book...</div>;
  }

  const idx = book.chapters.findIndex((c) => c.id === chapter.id);
  const prev = idx > 0 ? book.chapters[idx - 1] : null;
  const next = idx < book.chapters.length - 1 ? book.chapters[idx + 1] : null;
  const progress = Math.round(((idx + 1) / book.chapters.length) * 100);

  const sidebar = (
    <nav className="space-y-1">
      {book.chapters.map((c, i) => {
        const active = c.id === chapter.id;
        return (
          <Link
            key={c.id}
            to={`/book/${book.id}/${c.id}`}
            onClick={() => setNavOpen(false)}
            className={cn(
              "block rounded-lg px-3 py-2 text-sm leading-snug transition-colors",
              active
                ? "bg-teal-50 font-semibold text-teal-800"
                : "text-slate-600 hover:bg-muted2 hover:text-foreground"
            )}
          >
            <span className="mr-2 inline-block w-6 text-right text-xs text-muted">{i + 1}</span>
            {c.title}
          </Link>
        );
      })}
    </nav>
  );

  return (
    <div className="mx-auto max-w-7xl">
      {/* breadcrumb + actions */}
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Button variant="ghost" size="sm" asChild>
          <Link to="/library"><ChevronLeft className="h-4 w-4" /> Learning Hub</Link>
        </Button>
        <Badge variant={book.kind === "workbook" ? "amber" : "teal"}>
          {book.kind === "workbook" ? "Companion Workbook" : "Main Book"}
        </Badge>
        <span className="text-sm text-muted">{book.subtitle}</span>
        <div className="ml-auto flex items-center gap-2">
          <Button size="sm" variant="secondary" asChild>
            <a href={import.meta.env.BASE_URL + book.pdf.replace(/^\//, "")} download>
              <Download className="h-4 w-4" /> Download PDF
            </a>
          </Button>
          <Button size="sm" variant="outline" className="lg:hidden" onClick={() => setNavOpen((v) => !v)}>
            <List className="h-4 w-4" /> Chapters
          </Button>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-[280px_minmax(0,1fr)]">
        {/* sidebar (desktop) */}
        <aside className="hidden lg:block">
          <div className="sticky top-20 max-h-[calc(100vh-6rem)] overflow-y-auto rounded-xl border border-border bg-card p-4">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">
              Contents - {book.chapters.length} chapters
            </p>
            {sidebar}
            <div className="mt-4 border-t border-border pt-3">
              <p className="mb-1 flex justify-between text-xs text-muted">
                <span>Reading progress</span>
                <span>{progress}%</span>
              </p>
              <Progress value={progress} />
            </div>
          </div>
        </aside>

        {/* mobile chapter drawer */}
        {navOpen && (
          <div className="fixed inset-0 z-50 lg:hidden">
            <div className="absolute inset-0 bg-slate-950/40" onClick={() => setNavOpen(false)} />
            <div className="absolute inset-y-0 left-0 w-80 max-w-[85vw] overflow-y-auto bg-card p-4 shadow-xl">
              <div className="mb-3 flex items-center justify-between">
                <p className="text-sm font-semibold">Chapters</p>
                <Button size="icon" variant="ghost" onClick={() => setNavOpen(false)}>
                  <X className="h-4 w-4" />
                </Button>
              </div>
              {sidebar}
            </div>
          </div>
        )}

        {/* content */}
        <article className="min-w-0 rounded-xl border border-border bg-card px-5 py-6 sm:px-8 sm:py-8">
          <div className="mb-6 border-b border-border pb-3">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted">
              {book.title} - Draft Edition
            </p>
            <h1 className="mt-1 text-2xl font-bold text-foreground">{chapter.title}</h1>
          </div>
          {!loaded ? (
            <p className="py-16 text-center text-muted">Loading chapter...</p>
          ) : (
            <Markdown
              source={loaded.md}
              baseDir={bookDir(book.id)}
              persistenceKey={book.kind === "workbook" ? `${book.id}:${chapter.id}` : undefined}
            />
          )}

          {/* prev / next */}
          <div className="mt-10 flex items-center justify-between gap-3 border-t border-border pt-5">
            {prev ? (
              <Button variant="outline" size="sm" onClick={() => navigate(`/book/${book.id}/${prev.id}`)}>
                <ChevronLeft className="h-4 w-4" /> {prev.title.length > 30 ? prev.title.slice(0, 30) + "..." : prev.title}
              </Button>
            ) : (
              <span />
            )}
            {next ? (
              <Button size="sm" onClick={() => navigate(`/book/${book.id}/${next.id}`)}>
                {next.title.length > 30 ? next.title.slice(0, 30) + "..." : next.title} <ArrowRight className="h-4 w-4" />
              </Button>
            ) : (
              <Button variant="secondary" size="sm" asChild>
                <Link to="/library">Back to the Learning Hub <ArrowRight className="h-4 w-4" /></Link>
              </Button>
            )}
          </div>
        </article>
      </div>
    </div>
  );
}
