import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  BookOpen,
  Download,
  FlaskConical,
  Gamepad2,
  GraduationCap,
  ShieldCheck,
  UploadCloud,
  Workflow,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadManifest } from "@/lib/content";

export default function HomePage() {
  const [counts, setCounts] = useState({ chapters: 0, labs: 0, tutorials: 0 });

  useEffect(() => {
    loadManifest()
      .then((m) =>
        setCounts({
          chapters: m.books.reduce((acc, b) => acc + b.chapters.length, 0),
          labs: m.books.find((b) => b.kind === "workbook")?.chapters.length ?? 0,
          tutorials: m.tutorials.length,
        })
      )
      .catch(() => undefined);
  }, []);

  return (
    <div className="space-y-12">
      {/* Hero */}
      <section className="hero-grid relative overflow-hidden rounded-2xl border border-border bg-card px-6 py-12 text-center sm:px-10 sm:py-16">
        <div className="pointer-events-none absolute -right-16 -top-16 h-64 w-64 rounded-full bg-teal-100/60 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-16 -left-16 h-64 w-64 rounded-full bg-cyan-100/60 blur-3xl" />
        <Badge variant="amber" className="mb-4">Draft Edition - complete and runnable</Badge>
        <h1 className="mx-auto max-w-3xl text-balance text-4xl font-extrabold tracking-tight sm:text-5xl">
          Master{" "}
          <span className="text-primary">scikit-learn</span> the way production teams do
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-balance text-base text-muted sm:text-lg">
          Two books, an 11-part engineering series, and a 3D pipeline game - all
          built around one honest system: <strong>AttritionGuard</strong>, a
          leak-free, drift-monitored ML service you can run in minutes.
        </p>
        <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
          <Button size="lg" asChild>
            <Link to="/book/main-book"><BookOpen className="h-5 w-5" /> Start reading</Link>
          </Button>
          <Button size="lg" variant="secondary" asChild>
            <Link to="/game"><Gamepad2 className="h-5 w-5" /> Play Pipeline Quest</Link>
          </Button>
          <Button size="lg" variant="outline" asChild>
            <Link to="/library">Explore the hub</Link>
          </Button>
        </div>
        <div className="mx-auto mt-8 grid max-w-2xl grid-cols-3 gap-4 text-center">
          <div className="rounded-xl border border-border bg-background/70 px-3 py-4">
            <p className="text-2xl font-extrabold text-primary">{counts.chapters || "26"}</p>
            <p className="text-xs text-muted">book chapters online</p>
          </div>
          <div className="rounded-xl border border-border bg-background/70 px-3 py-4">
            <p className="text-2xl font-extrabold text-primary">{counts.labs || "13"}</p>
            <p className="text-xs text-muted">labs, key & checklists</p>
          </div>
          <div className="rounded-xl border border-border bg-background/70 px-3 py-4">
            <p className="text-2xl font-extrabold text-primary">{counts.tutorials || "11"}</p>
            <p className="text-xs text-muted">tutorial parts</p>
          </div>
        </div>
      </section>

      {/* What you get */}
      <section>
        <h2 className="text-center text-2xl font-bold">One suite, four ways to learn</h2>
        <p className="mx-auto mt-2 max-w-2xl text-center text-sm text-muted">
          Every page, every lab and every round of the game shares the same
          project, the same numbers and the same vocabulary - learn it once,
          meet it everywhere.
        </p>
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              icon: BookOpen,
              title: "Main Book",
              text: "Ten chapters from first principles to drift monitoring, with runnable code and real outputs.",
              to: "/book/main-book",
              cta: "Read the book",
            },
            {
              icon: FlaskConical,
              title: "Companion Workbook",
              text: "Ten labs with worksheets, debugging challenges, self-assessment rubrics and a full answer key.",
              to: "/book/companion-workbook",
              cta: "Open the labs",
            },
            {
              icon: GraduationCap,
              title: "Tutorial Series",
              text: "Eleven standalone parts rebuild AttritionGuard from an empty folder - Target, Concept, Implementation, Verification.",
              to: "/tutorials",
              cta: "Build along",
            },
            {
              icon: Gamepad2,
              title: "Pipeline Quest 3D",
              text: "Route data cubes through the six-layer pipeline and dodge the classic leaks in a 3D browser game.",
              to: "/game",
              cta: "Play now",
            },
          ].map((f) => (
            <Card key={f.title} className="flex flex-col">
              <CardHeader>
                <f.icon className="h-6 w-6 text-primary" />
                <CardTitle className="mt-2 text-base">{f.title}</CardTitle>
                <CardDescription>{f.text}</CardDescription>
              </CardHeader>
              <CardContent className="mt-auto">
                <Button size="sm" variant="outline" asChild>
                  <Link to={f.to}>{f.cta}</Link>
                </Button>
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* The project strip */}
      <section className="rounded-2xl border border-border bg-gradient-to-br from-teal-50 to-cyan-50 p-6 sm:p-10">
        <div className="grid items-center gap-8 lg:grid-cols-2">
          <div>
            <Badge variant="teal" className="mb-3">
              <Workflow className="h-3.5 w-3.5" /> The running project
            </Badge>
            <h2 className="text-2xl font-bold">AttritionGuard, end to end</h2>
            <p className="mt-3 text-sm leading-relaxed text-slate-700">
              A deterministic synthetic HR dataset (1,200 employees, 19.1%
              attrition, seed 42) flows through a leak-free
              <code className="mx-1 rounded bg-white/80 px-1.5 py-0.5 text-[13px] text-teal-800">ColumnTransformer</code>
              pipeline into five candidate models. The winner ships as a
              versioned artifact behind a validated FastAPI endpoint, watched by
              a PSI drift alarm. Every number in the suite is reproducible with
              four commands.
            </p>
            <div className="mt-5 flex flex-wrap gap-2">
              {["60/20/20 stratified split", "Test fold touched once", "Test AUC 0.8045", "Threshold 0.32", "PSI alarms 0.10 / 0.25", "9 tests green"].map((chip) => (
                <span key={chip} className="rounded-full border border-teal-200 bg-white/80 px-3 py-1 text-xs font-medium text-teal-800">
                  {chip}
                </span>
              ))}
            </div>
            <div className="mt-6 flex flex-wrap gap-3">
              <Button variant="secondary" asChild>
                <Link to="/tutorials/part-00-introduction">Start the tutorials</Link>
              </Button>
              <Button variant="outline" asChild>
                <Link to="/uploader"><UploadCloud className="h-4 w-4" /> Upload your own content</Link>
              </Button>
            </div>
          </div>
          <img
            src={import.meta.env.BASE_URL + "content/assets/fig-pipeline-flow.png"}
            alt="End-to-end flow of the AttritionGuard pipeline"
            loading="lazy"
            className="w-full rounded-xl border border-border bg-white shadow-sm"
          />
        </div>
      </section>

      {/* Downloads + comics */}
      <section className="grid gap-6 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><Download className="h-5 w-5 text-primary" /> Download the PDFs</CardTitle>
            <CardDescription>
              The polished Draft Edition of each book, ready for print or your e-reader.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-2">
            <Button variant="secondary" size="sm" asChild>
              <a href={import.meta.env.BASE_URL + "content/books/main-book.pdf"} download>Main Book (PDF, 62 pages)</a>
            </Button>
            <Button variant="secondary" size="sm" asChild>
              <a href={import.meta.env.BASE_URL + "content/books/companion-workbook.pdf"} download>Companion Workbook (PDF, 41 pages)</a>
            </Button>
          </CardContent>
        </Card>
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><ShieldCheck className="h-5 w-5 text-primary" /> About the author</CardTitle>
            <CardDescription>
              Sean Wong - Enterprise Architect, AI-Native Full-Stack Developer, ACTA-certified Technical Trainer (Singapore)
            </CardDescription>
          </CardHeader>
          <CardContent>
            <p className="text-sm leading-relaxed text-slate-700">
              Sean Wong works at the intersection of agentic AI engineering and
              cybersecurity operations, designing secure, AI-augmented systems
              for high-stakes environments. Through training in Singapore and
              regulated industries, he helps engineers and technical leaders
              move from experimental AI pilots to resilient production systems.
              This suite is that journey, distilled: classical machine
              learning, done with the discipline of a platform engineer.
            </p>
          </CardContent>
        </Card>
      </section>
    </div>
  );
}
