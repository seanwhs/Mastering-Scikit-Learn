import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Download, FileText, Image as ImageIcon, PlayCircle, ScrollText } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadManifest, type Manifest } from "@/lib/content";

export default function Library() {
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    loadManifest()
      .then(setManifest)
      .catch(() => setError(true));
  }, []);

  if (error) return <p className="py-20 text-center text-rose-600">Could not load the content manifest.</p>;
  if (!manifest) return <p className="py-20 text-center text-muted">Loading the learning hub...</p>;

  const comics = manifest.media.filter((m) => m.category === "comics");
  const videos = manifest.media.filter((m) => m.category === "videos");
  const stories = manifest.media.filter((m) => m.category === "stories");

  return (
    <div className="space-y-10">
      <header className="rounded-xl border border-border bg-card p-6">
        <h1 className="text-2xl font-bold">Learning Hub</h1>
        <p className="mt-1 max-w-2xl text-sm text-muted">
          Everything lives here: both books (readable online, downloadable as
          PDF), the eleven-part tutorial series, the cartoon library, sample
          videos and stories. Your uploaded items stay in the{" "}
          <Link className="text-accent underline" to="/uploader">Uploader & Library</Link>.
        </p>
      </header>

      {/* Books */}
      <section>
        <h2 className="mb-3 text-lg font-semibold">The Two-Book Suite</h2>
        <div className="grid gap-4 md:grid-cols-2">
          {manifest.books.map((b) => (
            <Card key={b.id}>
              <CardHeader>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <CardTitle className="text-lg">{b.title}</CardTitle>
                    <CardDescription className="mt-1">{b.subtitle}</CardDescription>
                  </div>
                  <Badge variant={b.kind === "workbook" ? "amber" : "teal"}>
                    {b.kind === "workbook" ? "Workbook" : "Book 1"}
                  </Badge>
                </div>
              </CardHeader>
              <CardContent>
                <p className="text-sm text-muted">
                  {b.chapters.length} chapters - full text online, with the
                  polished Draft Edition PDF one click away.
                </p>
                <div className="mt-4 flex flex-wrap gap-2">
                  <Button size="sm" asChild>
                    <Link to={`/book/${b.id}`}>Read online</Link>
                  </Button>
                  <Button size="sm" variant="secondary" asChild>
                    <a href={import.meta.env.BASE_URL + b.pdf.replace(/^\//, "")} download>
                      <Download className="h-4 w-4" /> PDF
                    </a>
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* Tutorials */}
      <section>
        <h2 className="mb-3 text-lg font-semibold">Engineering Tutorial Series</h2>
        <Card>
          <CardContent className="pt-5">
            <ul className="grid gap-1 sm:grid-cols-2">
              {manifest.tutorials
                .slice()
                .sort((a, b) => a.part - b.part)
                .map((t) => (
                  <li key={t.id}>
                    <Link
                      to={`/tutorials/${t.id}`}
                      className="flex items-center gap-2 rounded-lg px-3 py-2 text-sm text-slate-700 transition-colors hover:bg-muted2 hover:text-teal-800"
                    >
                      <FileText className="h-4 w-4 shrink-0 text-cyan-700" />
                      <span className="font-mono text-xs text-muted">
                        {String(t.part).padStart(2, "0")}
                      </span>
                      {t.title}
                    </Link>
                  </li>
                ))}
            </ul>
          </CardContent>
        </Card>
      </section>

      {/* Comics */}
      <section>
        <h2 className="mb-3 text-lg font-semibold">Mental-Model Cartoons</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {comics.map((c) => (
            <Card key={c.id} className="overflow-hidden">
              <img
                src={import.meta.env.BASE_URL + (c.file ?? "").replace(/^\//, "")}
                alt={c.title}
                loading="lazy"
                className="aspect-[49/30] w-full bg-white object-cover"
              />
              <CardContent className="pt-3">
                <p className="flex items-center gap-2 text-sm font-medium">
                  <ImageIcon className="h-4 w-4 text-amber-600" /> {c.title}
                </p>
                {c.note && <p className="mt-1 text-xs text-muted">{c.note}</p>}
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* Videos + Stories */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section>
          <h2 className="mb-3 text-lg font-semibold">Sample Videos</h2>
          <Card>
            <CardContent className="space-y-3 pt-5">
              {videos.map((v) => (
                <a
                  key={v.id}
                  href={v.link}
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-start gap-3 rounded-lg border border-border p-3 transition-colors hover:bg-muted2"
                >
                  <PlayCircle className="mt-0.5 h-5 w-5 shrink-0 text-cyan-700" />
                  <span>
                    <span className="block text-sm font-medium">{v.title}</span>
                    <span className="block text-xs text-muted">{v.note}</span>
                  </span>
                </a>
              ))}
            </CardContent>
          </Card>
        </section>
        <section>
          <h2 className="mb-3 text-lg font-semibold">Stories from the Field</h2>
          <Card>
            <CardContent className="space-y-3 pt-5">
              {stories.map((s) =>
                s.link?.startsWith("/") ? (
                  <Link
                    key={s.id}
                    to={s.link}
                    className="flex items-start gap-3 rounded-lg border border-border p-3 transition-colors hover:bg-muted2"
                  >
                    <ScrollText className="mt-0.5 h-5 w-5 shrink-0 text-teal-700" />
                    <span>
                      <span className="block text-sm font-medium">{s.title}</span>
                      <span className="block text-xs text-muted">{s.note}</span>
                    </span>
                  </Link>
                ) : (
                  <a
                    key={s.id}
                    href={s.link}
                    target="_blank"
                    rel="noreferrer"
                    className="flex items-start gap-3 rounded-lg border border-border p-3 transition-colors hover:bg-muted2"
                  >
                    <ScrollText className="mt-0.5 h-5 w-5 shrink-0 text-teal-700" />
                    <span>
                      <span className="block text-sm font-medium">{s.title}</span>
                      <span className="block text-xs text-muted">{s.note}</span>
                    </span>
                  </a>
                )
              )}
            </CardContent>
          </Card>
        </section>
      </div>
    </div>
  );
}
