import { withBase } from "./utils";

export interface ChapterMeta {
  id: string;
  title: string;
  file: string;
}

export interface BookMeta {
  id: string;
  title: string;
  subtitle: string;
  kind: "book" | "workbook";
  pdf: string;
  cover: string;
  chapters: ChapterMeta[];
}

export interface TutorialMeta {
  id: string;
  part: number;
  title: string;
  file: string;
}

export interface MediaMeta {
  id: string;
  title: string;
  category: "comics" | "videos" | "stories";
  file?: string;
  link?: string;
  note?: string;
}

export interface Manifest {
  books: BookMeta[];
  tutorials: TutorialMeta[];
  media: MediaMeta[];
}

export interface SearchResult {
  type: "book" | "workbook" | "tutorial";
  bookId?: string;
  chapterId?: string;
  tutorialId?: string;
  title: string;
  snippet: string;
}

let manifestPromise: Promise<Manifest> | null = null;
let searchIndexPromise: Promise<SearchResult[]> | null = null;

export function loadManifest(): Promise<Manifest> {
  if (!manifestPromise) {
    manifestPromise = fetch(withBase("content/manifest.json"))
      .then((r) => {
        if (!r.ok) throw new Error(`manifest fetch failed: ${r.status}`);
        return r.json() as Promise<Manifest>;
      })
      .catch((e) => {
        manifestPromise = null;
        throw e;
      });
  }
  return manifestPromise;
}

export function loadSearchIndex(): Promise<SearchResult[]> {
  if (!searchIndexPromise) {
    searchIndexPromise = fetch(withBase("content/search-index.json"))
      .then((r) => {
        if (!r.ok) throw new Error(`search index fetch failed: ${r.status}`);
        return r.json() as Promise<SearchResult[]>;
      })
      .catch((e) => {
        searchIndexPromise = null;
        throw e;
      });
  }
  return searchIndexPromise;
}

export function fetchMarkdown(bookId: string, chapter: ChapterMeta): Promise<string> {
  return fetch(withBase(`content/books/${bookId}/${chapter.file}`)).then((r) => {
    if (!r.ok) throw new Error(`chapter fetch failed: ${r.status}`);
    return r.text();
  });
}

export function fetchTutorial(slug: string): Promise<string> {
  return fetch(withBase(`content/tutorials/${slug}.md`)).then((r) => {
    if (!r.ok) throw new Error(`tutorial fetch failed: ${r.status}`);
    return r.text();
  });
}

/** The markdown base dir, used to resolve relative image paths inside a file. */
export function bookDir(bookId: string): string {
  return `content/books/${bookId}`;
}

export function tutorialDir(): string {
  return "content/tutorials";
}
