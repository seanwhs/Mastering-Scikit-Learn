import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Resolve a path under the site base (works on GitHub Pages project URLs). */
export function withBase(path: string): string {
  const base = import.meta.env.BASE_URL.endsWith("/")
    ? import.meta.env.BASE_URL
    : `${import.meta.env.BASE_URL}/`;
  return `${base}${path.replace(/^\//, "")}`;
}

/** Resolve an image referenced inside a seeded markdown file.
 * Normalizes "." and ".." segments lexically (URL space does not do this
 * relative to the base path, which would break "../assets/..."). */
export function resolveContentAsset(src: string, mdBaseDir: string): string {
  if (/^(https?:)?\/\//i.test(src) || src.startsWith("data:")) return src;
  if (src.startsWith("/")) return withBase(normalizePath(src));
  return withBase(normalizePath(`${mdBaseDir}/${src}`));
}

function normalizePath(p: string): string {
  const parts: string[] = [];
  for (const seg of p.split("/")) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") parts.pop();
    else parts.push(seg);
  }
  return parts.join("/");
}
