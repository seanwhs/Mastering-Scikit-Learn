import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BookOpen, FileText, Search, CornerDownLeft } from "lucide-react";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { loadSearchIndex, type SearchResult } from "@/lib/content";
import { cn } from "@/lib/utils";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

function score(result: SearchResult, q: string): number {
  const title = result.title.toLowerCase();
  const body = result.snippet.toLowerCase();
  if (title.includes(q)) return 2;
  if (body.includes(q)) return 1;
  return 0;
}

export default function SearchDialog({ open, onOpenChange }: Props) {
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState<SearchResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (open && !index && !error) {
      loadSearchIndex()
        .then(setIndex)
        .catch(() => setError("Search index could not be loaded."));
    }
  }, [open, index, error]);

  useEffect(() => {
    if (open) {
      setActive(0);
      setTimeout(() => inputRef.current?.focus(), 50);
    }
  }, [open]);

  const results = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!index || q.length < 2) return [];
    return index
      .map((r) => ({ r, s: score(r, q) }))
      .filter(({ s }) => s > 0)
      .sort((a, b) => b.s - a.s)
      .slice(0, 12)
      .map(({ r }) => r);
  }, [index, query]);

  const go = (r: SearchResult) => {
    onOpenChange(false);
    if (r.type === "tutorial") {
      navigate(`/tutorials/${r.tutorialId}`);
    } else if (r.bookId && r.chapterId) {
      navigate(`/book/${r.bookId}/${r.chapterId}`);
    }
  };

  const typeBadge = (r: SearchResult) => {
    if (r.type === "tutorial") return { label: "Tutorial", variant: "cyan" as const };
    if (r.type === "workbook") return { label: "Workbook", variant: "amber" as const };
    return { label: "Book", variant: "teal" as const };
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-xl p-0 overflow-hidden">
        <DialogHeader className="sr-only">
          <DialogTitle>Search the curriculum</DialogTitle>
        </DialogHeader>
        <div className="flex items-center gap-2 border-b border-border px-4 py-3">
          <Search className="h-4 w-4 shrink-0 text-muted" />
          <Input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") { e.preventDefault(); setActive((a) => Math.min(a + 1, results.length - 1)); }
              if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)); }
              if (e.key === "Enter" && results[active]) go(results[active]);
            }}
            placeholder="Search books, labs and tutorials... (leak, PSI, threshold, DBSCAN)"
            className="border-0 shadow-none focus-visible:ring-0"
          />
        </div>
        <div className="max-h-[55vh] overflow-y-auto">
          {!index && !error && (
            <p className="px-4 py-6 text-sm text-muted">Loading the curriculum index...</p>
          )}
          {error && <p className="px-4 py-6 text-sm text-rose-600">{error}</p>}
          {index && query.trim().length < 2 && (
            <p className="px-4 py-6 text-sm text-muted">
              Type at least two characters. The index covers both books, every
              workbook lab and all eleven tutorial parts.
            </p>
          )}
          {index && query.trim().length >= 2 && results.length === 0 && (
            <p className="px-4 py-6 text-sm text-muted">No matches - try "leak", "PSI", "threshold" or "ensemble".</p>
          )}
          {results.map((r, i) => {
            const badge = typeBadge(r);
            return (
              <button
                key={`${r.type}-${r.bookId ?? ""}-${r.chapterId ?? r.tutorialId}`}
                onClick={() => go(r)}
                onMouseEnter={() => setActive(i)}
                className={cn(
                  "flex w-full items-start gap-3 px-4 py-3 text-left transition-colors",
                  i === active ? "bg-muted2" : "hover:bg-muted2/60"
                )}
              >
                {r.type === "tutorial" ? (
                  <FileText className="mt-0.5 h-4 w-4 shrink-0 text-cyan-700" />
                ) : (
                  <BookOpen className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
                )}
                <span className="min-w-0 flex-1">
                  <span className="flex items-center gap-2">
                    <Badge variant={badge.variant}>{badge.label}</Badge>
                    <span className="truncate text-sm font-medium">{r.title}</span>
                  </span>
                  <span className="mt-1 block truncate text-xs text-muted">{r.snippet}</span>
                </span>
                {i === active && <CornerDownLeft className="mt-1 h-4 w-4 shrink-0 text-muted" />}
              </button>
            );
          })}
        </div>
      </DialogContent>
    </Dialog>
  );
}
