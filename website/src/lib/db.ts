import { get, set, del, keys } from "idb-keyval";

export type UploadCategory = "books" | "docs" | "comics" | "videos" | "stories";

export interface UploadItem {
  id: string;
  title: string;
  category: UploadCategory;
  kind: "file" | "link" | "text";
  fileName?: string;
  mimeType?: string;
  size?: number;
  addedAt: string;
  /** stored payload: Blob for files, plain text for links/text */
  blobKey?: string;
  text?: string;
}

const METADATA_KEY = "uploader:metadata";
const BLOB_PREFIX = "uploader:blob:";

export async function listUploads(): Promise<UploadItem[]> {
  const stored = await get<UploadItem[]>(METADATA_KEY);
  return stored ?? [];
}

async function saveMetadata(items: UploadItem[]) {
  await set(METADATA_KEY, items);
}

export async function addUpload(item: UploadItem, blob?: Blob): Promise<UploadItem[]> {
  const items = await listUploads();
  if (blob) await set(`${BLOB_PREFIX}${item.id}`, blob);
  const next = [item, ...items];
  await saveMetadata(next);
  return next;
}

export async function removeUpload(id: string): Promise<UploadItem[]> {
  const items = await listUploads();
  await del(`${BLOB_PREFIX}${id}`);
  const next = items.filter((i) => i.id !== id);
  await saveMetadata(next);
  return next;
}

export async function getBlob(id: string): Promise<Blob | undefined> {
  return get<Blob>(`${BLOB_PREFIX}${id}`);
}

/** Remove every stored blob that no longer has a metadata entry (self-heal). */
export async function pruneOrphanBlobs(): Promise<void> {
  const items = await listUploads();
  const live = new Set(items.map((i) => `${BLOB_PREFIX}${i.id}`));
  const all = await keys();
  for (const k of all) {
    if (typeof k === "string" && k.startsWith(BLOB_PREFIX) && !live.has(k)) {
      await del(k);
    }
  }
}

/** Exportable manifest: metadata plus small text payloads (links/stories). */
export function exportManifest(items: UploadItem[]): string {
  return JSON.stringify(
    { exportedAt: new Date().toISOString(), note: "Blob payloads live in the browser's IndexedDB; re-upload files after importing this manifest on another device.", items },
    null,
    2
  );
}

export async function importManifest(json: string): Promise<UploadItem[]> {
  const parsed = JSON.parse(json) as { items?: UploadItem[] };
  if (!Array.isArray(parsed.items)) throw new Error("manifest missing items[]");
  const existing = await listUploads();
  const seen = new Set(existing.map((i) => i.id));
  const merged = [...parsed.items.filter((i) => !seen.has(i.id)), ...existing];
  await saveMetadata(merged);
  return merged;
}
