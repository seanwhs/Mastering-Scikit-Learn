// SPA fallback for GitHub Pages: copy index.html to 404.html so client-side
// routes resolve when a visitor lands directly on a deep link.
import { copyFileSync, existsSync } from "node:fs";
import { join } from "node:path";

const dist = new URL("../dist", import.meta.url).pathname;
const index = join(dist, "index.html");
const fallback = join(dist, "404.html");

if (!existsSync(index)) {
  console.error("spa-fallback: dist/index.html not found - run `vite build` first");
  process.exit(1);
}
copyFileSync(index, fallback);
console.log("spa-fallback: wrote dist/404.html (client-side routing safe on GitHub Pages)");
