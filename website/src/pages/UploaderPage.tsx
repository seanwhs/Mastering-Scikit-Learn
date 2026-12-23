import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Download,
  FileText,
  Film,
  Image as ImageIcon,
  Import,
  Link2,
  ScrollText,
  Trash2,
  UploadCloud,
} from "lucide-react";
import mammoth from "mammoth";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import Markdown from "@/components/Markdown";
import {
  addUpload,
  exportManifest,
  getBlob,
  importManifest,
  listUploads,
  pruneOrphanBlobs,
  removeUpload,
  type UploadCategory,
  type UploadItem,
} from "@/lib/db";

const CATEGORY_META: Record<UploadCategory, { label: string; icon: typeof FileText; hint: string }> = {
  books: { label: "Books", icon: BookOpen, hint: ".docx / .pdf" },
  docs: { label: "Docs", icon: FileText, hint: ".md / .txt" },
  comics: { label: "Comics", icon: ImageIcon, hint: "images" },
  videos: { label: "Videos", icon: Film, hint: ".mp4 / links" },
  stories: { label: "Stories", icon: ScrollText, hint: "text" },
};

function guessCategory(fileName: string): UploadCategory {
  const ext = fileName.toLowerCase().split(".").pop() ?? "";
  if (["docx", "pdf", "epub"].includes(ext)) return "books";
  if (["mp4", "webm", "mov"].includes(ext)) return "videos";
  if (["png", "jpg", "jpeg", "gif", "webp", "svg"].includes(ext)) return "comics";
  return "docs";
}

function categoryIcon(item: UploadItem) {
  const meta = Object.values(CATEGORY_META).find((m) => m.label.toLowerCase() === item.category);
  return meta?.icon ?? FileText;
}

export default function UploaderPage() {
  const [items, setItems] = useState<UploadItem[]>([]);
  const [category, setCategory] = useState<UploadCategory>("docs");
  const [linkUrl, setLinkUrl] = useState("");
  const [linkTitle, setLinkTitle] = useState("");
  const [storyTitle, setStoryTitle] = useState("");
  const [storyText, setStoryText] = useState("");
  const [viewing, setViewing] = useState<{ item: UploadItem; url?: string; html?: string; text?: string } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const importInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    pruneOrphanBlobs().catch(() => undefined);
    listUploads().then(setItems).catch(() => setNotice("IndexedDB is unavailable in this browser context."));
  }, []);

  const flash = (msg: string) => {
    setNotice(msg);
    setTimeout(() => setNotice(null), 3200);
  };

  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      for (const file of Array.from(files)) {
        const cat = guessCategory(file.name);
        const item: UploadItem = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          title: file.name.replace(/\.[^.]+$/, ""),
          category: cat,
          kind: "file",
          fileName: file.name,
          mimeType: file.type || undefined,
          size: file.size,
          addedAt: new Date().toISOString(),
          blobKey: "yes",
        };
        await addUpload(item, file);
      }
      setItems(await listUploads());
      flash("Stored in IndexedDB - it persists across reloads in this browser.");
    },
    []
  );

  const addLink = async () => {
    if (!linkUrl.trim()) return;
    await addUpload({
      id: `${Date.now()}-link`,
      title: linkTitle.trim() || linkUrl.trim(),
      category,
      kind: "link",
      text: linkUrl.trim(),
      addedAt: new Date().toISOString(),
    });
    setLinkUrl("");
    setLinkTitle("");
    setItems(await listUploads());
    flash("Video link added to your library.");
  };

  const addStory = async () => {
    if (!storyText.trim()) return;
    await addUpload({
      id: `${Date.now()}-story`,
      title: storyTitle.trim() || "Untitled story",
      category: "stories",
      kind: "text",
      text: storyText.trim(),
      addedAt: new Date().toISOString(),
    });
    setStoryTitle("");
    setStoryText("");
    setItems(await listUploads());
    flash("Story saved to your library.");
  };

  const openItem = async (item: UploadItem) => {
    if (item.kind === "link") {
      setViewing({ item });
      window.open(item.text, "_blank", "noreferrer");
      return;
    }
    if (item.kind === "text") {
      setViewing({ item, text: item.text });
      return;
    }
    const blob = await getBlob(item.id);
    if (!blob) {
      flash("The blob for this item is missing - re-upload it.");
      return;
    }
    const url = URL.createObjectURL(blob);
    if (item.fileName?.toLowerCase().endsWith(".docx")) {
      const buffer = await blob.arrayBuffer();
      const result = await mammoth.convertToHtml({ arrayBuffer: buffer });
      setViewing({ item, url, html: result.value });
    } else {
      setViewing({ item, url });
    }
  };

  const deleteItem = async (id: string) => {
    setItems(await removeUpload(id));
    flash("Item removed.");
  };

  const download = async (item: UploadItem) => {
    if (item.kind === "text") {
      const url = URL.createObjectURL(new Blob([item.text ?? ""], { type: "text/plain" }));
      triggerDownload(url, `${item.title}.md`);
      return;
    }
    const blob = await getBlob(item.id);
    if (blob) triggerDownload(URL.createObjectURL(blob), item.fileName ?? item.title);
  };

  const grouped = useMemo(() => {
    const map = new Map<UploadCategory, UploadItem[]>();
    for (const item of items) {
      const arr = map.get(item.category) ?? [];
      arr.push(item);
      map.set(item.category, arr);
    }
    return map;
  }, [items]);

  const exportJson = async () => {
    const json = exportManifest(items);
    triggerDownload(
      URL.createObjectURL(new Blob([json], { type: "application/json" })),
      "library-manifest.json"
    );
    flash("Manifest exported - commit it under website/public/content/ to seed other readers.");
  };

  return (
    <div className="mx-auto max-w-6xl space-y-8">
      <header className="rounded-xl border border-border bg-card p-6">
        <h1 className="flex items-center gap-2 text-2xl font-bold">
          <UploadCloud className="h-6 w-6 text-primary" /> Content Uploader & Library
        </h1>
        <p className="mt-2 max-w-3xl text-sm text-muted">
          Upload and categorize books (.docx/.pdf), docs (.md/.txt), comics
          (images), videos (.mp4/links) and stories. Everything persists in
          your browser's IndexedDB; export the JSON manifest to commit a seed
          back to the repository.
        </p>
        {notice && (
          <p className="mt-3 rounded-lg border border-teal-200 bg-teal-50 px-3 py-2 text-sm text-teal-800">
            {notice}
          </p>
        )}
      </header>

      {/* Upload zone */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Add content</CardTitle>
          <CardDescription>
            Files are stored as blobs in IndexedDB - nothing leaves your browser.
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-6 lg:grid-cols-2">
          <div>
            <Label className="mb-2 block">Category for new files</Label>
            <div className="mb-3 flex flex-wrap gap-2">
              {(Object.keys(CATEGORY_META) as UploadCategory[]).map((c) => {
                const meta = CATEGORY_META[c];
                return (
                  <button
                    key={c}
                    onClick={() => setCategory(c)}
                    className={`flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
                      category === c
                        ? "border-teal-600 bg-teal-50 text-teal-800"
                        : "border-border bg-card text-slate-600 hover:bg-muted2"
                    }`}
                  >
                    <meta.icon className="h-3.5 w-3.5" />
                    {meta.label}
                    <span className="text-[10px] text-muted">{meta.hint}</span>
                  </button>
                );
              })}
            </div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                if (e.dataTransfer.files.length) void handleFiles(e.dataTransfer.files);
              }}
              onClick={() => fileInput.current?.click()}
              className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors ${
                dragOver ? "border-teal-600 bg-teal-50" : "border-border bg-muted2/50 hover:bg-muted2"
              }`}
            >
              <UploadCloud className="h-8 w-8 text-primary" />
              <p className="text-sm font-medium">Drop files here or click to browse</p>
              <p className="text-xs text-muted">
                .docx, .pdf, .md, .txt, images, .mp4/.webm
              </p>
              <input
                ref={fileInput}
                type="file"
                multiple
                className="hidden"
                onChange={(e) => {
                  if (e.target.files?.length) void handleFiles(e.target.files);
                  e.target.value = "";
                }}
              />
            </div>
          </div>

          <div className="space-y-5">
            <div className="space-y-2 rounded-xl border border-border p-4">
              <p className="flex items-center gap-2 text-sm font-medium">
                <Link2 className="h-4 w-4 text-cyan-700" /> Add a video link
              </p>
              <Input
                placeholder="Title (optional)"
                value={linkTitle}
                onChange={(e) => setLinkTitle(e.target.value)}
              />
              <Input
                placeholder="https://www.youtube.com/watch?v=..."
                value={linkUrl}
                onChange={(e) => setLinkUrl(e.target.value)}
              />
              <Button size="sm" variant="secondary" onClick={addLink}>
                Add link
              </Button>
            </div>
            <div className="space-y-2 rounded-xl border border-border p-4">
              <p className="flex items-center gap-2 text-sm font-medium">
                <ScrollText className="h-4 w-4 text-teal-700" /> Write a story
              </p>
              <Input
                placeholder="Story title"
                value={storyTitle}
                onChange={(e) => setStoryTitle(e.target.value)}
              />
              <textarea
                className="min-h-24 w-full rounded-lg border border-border bg-card px-3 py-2 text-sm shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600"
                placeholder="A field story, a lesson learned, a war story about a leak..."
                value={storyText}
                onChange={(e) => setStoryText(e.target.value)}
              />
              <Button size="sm" variant="secondary" onClick={addStory}>
                Save story
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Library */}
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold">
          Your library <Badge variant="secondary">{items.length} items</Badge>
        </h2>
        <div className="flex gap-2">
          <Button size="sm" variant="outline" onClick={exportJson}>
            <Download className="h-4 w-4" /> Export manifest
          </Button>
          <Button size="sm" variant="outline" onClick={() => importInput.current?.click()}>
            <Import className="h-4 w-4" /> Import manifest
          </Button>
          <input
            ref={importInput}
            type="file"
            accept=".json"
            className="hidden"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              try {
                setItems(await importManifest(await file.text()));
                flash("Manifest imported - file blobs from other devices must be re-uploaded.");
              } catch (err) {
                flash(`Import failed: ${(err as Error).message}`);
              }
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {items.length === 0 ? (
        <Card>
          <CardContent className="py-12 text-center text-sm text-muted">
            Nothing here yet. Upload a chapter draft, a comic, a training video
            or write a story - or import the repository's{" "}
            <code className="rounded bg-muted2 px-1 py-0.5">library-manifest.json</code> seed.
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-6">
          {[...grouped.entries()].map(([cat, group]) => {
            const meta = CATEGORY_META[cat];
            return (
              <section key={cat}>
                <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold uppercase tracking-wide text-muted">
                  <meta.icon className="h-4 w-4" /> {meta.label}
                  <Badge variant="secondary">{group.length}</Badge>
                </h3>
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {group.map((item) => {
                    const Icon = categoryIcon(item);
                    return (
                      <Card key={item.id} className="flex flex-col">
                        <CardContent className="flex-1 pt-5">
                          <div className="flex items-start justify-between gap-2">
                            <Icon className="h-5 w-5 shrink-0 text-primary" />
                            <Badge variant="secondary" className="text-[10px]">
                              {item.kind === "file" && item.size
                                ? `${(item.size / 1024).toFixed(0)} KB`
                                : item.kind}
                            </Badge>
                          </div>
                          <p className="mt-2 break-words text-sm font-medium">{item.title}</p>
                          <p className="text-xs text-muted">
                            added {new Date(item.addedAt).toLocaleDateString()}
                          </p>
                        </CardContent>
                        <div className="flex flex-wrap gap-1.5 p-3 pt-0">
                          <Button size="sm" variant="outline" onClick={() => void openItem(item)}>
                            View
                          </Button>
                          <Button size="sm" variant="ghost" onClick={() => void download(item)}>
                            <Download className="h-3.5 w-3.5" />
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            className="text-rose-600 hover:text-rose-700"
                            onClick={() => void deleteItem(item.id)}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                      </Card>
                    );
                  })}
                </div>
              </section>
            );
          })}
        </div>
      )}

      {/* Viewer */}
      <Dialog open={!!viewing} onOpenChange={(open) => { if (!open) { setViewing(null); } }}>
        <DialogContent className="max-w-3xl">
          <DialogHeader>
            <DialogTitle className="break-words pr-8">{viewing?.item.title}</DialogTitle>
            <DialogDescription>
              {viewing?.item.category} - {viewing?.item.fileName ?? "text"}
            </DialogDescription>
          </DialogHeader>
          {viewing?.html && (
            <div
              className="prose-book max-h-[60vh] overflow-y-auto rounded-lg border border-border p-4"
              dangerouslySetInnerHTML={{ __html: viewing.html }}
            />
          )}
          {viewing?.text !== undefined && (
            <div className="max-h-[60vh] overflow-y-auto rounded-lg border border-border p-4">
              <Markdown
                source={viewing.text}
                baseDir="content/books/main-book"
                persistenceKey={`upload:${viewing.item.id}`}
              />
            </div>
          )}
          {viewing?.url && !viewing.html && !viewing.text && (
            viewing.item.mimeType?.startsWith("video/") ? (
              <video src={viewing.url} controls className="max-h-[60vh] w-full rounded-lg bg-black" />
            ) : viewing.item.mimeType?.startsWith("image/") ? (
              <img src={viewing.url} alt={viewing.item.title} className="max-h-[60vh] w-full rounded-lg object-contain" />
            ) : (
              <iframe src={viewing.url} title={viewing.item.title} className="h-[60vh] w-full rounded-lg border border-border" />
            )
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}

function triggerDownload(url: string, fileName: string) {
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
