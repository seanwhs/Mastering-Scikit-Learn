# website/ - Interactive Learning Portal

A self-contained React 19 + Vite + TypeScript single-page app that carries the
entire **Mastering Scikit-Learn** curriculum: both books, the eleven-part
tutorial series, the **Pipeline Quest** 3D game (React Three Fiber), a
content uploader/library, and full-text search - all seeded, all readable
online, with both book PDFs one click away.

## Stack

| Layer | Choice |
|---|---|
| Framework | React 19 + Vite 7 + TypeScript 5 |
| Routing | React Router DOM v7 (`basename` tracks Vite's base) |
| Styling | Tailwind CSS v4 (`@tailwindcss/vite`) + shadcn/ui-style components (Radix primitives) |
| 3D | React Three Fiber v9 + drei v10 |
| Markdown | react-markdown + remark-gfm + rehype-highlight (GFM tables, task lists, code highlighting) |
| Persistence | IndexedDB via `idb-keyval` (uploader), localStorage (checklist progress) |
| Lockfile | `package-lock.json` committed and synced with `package.json` - `npm ci` works in CI |

## Local development

```bash
cd website
npm ci          # deterministic install (or: npm install)
npm run dev     # http://localhost:5173
```

## Local production verification (project-pages style)

```bash
VITE_BASE=/RepoName/ npm run build
npx serve dist -s
# open http://localhost:3000/RepoName/
```

The build also writes `dist/404.html` (copy of `index.html`) so deep links
like `/RepoName/book/main-book/ch-03` survive GitHub Pages' static hosting.

## Deploying to GitHub Pages

**Monorepo:** push this repository, set *Settings -> Pages -> Source: GitHub
Actions*. The workflow (`.github/workflows/deploy-pages.yml` at the repo root)
runs `npm ci`, injects `VITE_BASE=/<repo-name>/`, builds, and deploys.

**Standalone:** copy only this `website/` folder into a new repository, push,
enable Pages with the same workflow file at the new repo's
`.github/workflows/deploy-pages.yml`. The workflow auto-detects the layout
(monorepo vs standalone) - no path, lockfile or router edits needed.

## Content seeding (`public/content/`)

```
public/content/
|-- manifest.json          # books + chapters, tutorials, comics/videos/stories
|-- search-index.json      # 39 pre-built entries for the Ctrl-K search
|-- books/
|   |-- main-book/         # 15 markdown chapters (preface, ch-01..ch-10, appendices)
|   |-- main-book.pdf
|   |-- companion-workbook/# 13 markdown chapters (intro, labs 1-10, answer key, checklist)
|   `-- companion-workbook.pdf
|-- tutorials/             # part-00 ... part-10, verbatim from the repo's tutorials/
|-- assets/                # every book figure and cartoon
|-- comics/                # the five-cartoon mental-model library
`-- stories/               # two field stories
```

The workbook reader's `- [ ]` checklists are interactive and persist per
chapter in `localStorage`, so learners can track lab progress.

## Uploader & library

The `/uploader` page stores user content (books `.docx`/`.pdf`, docs
`.md`/`.txt`, comics (images), videos (`.mp4` or links) and stories) in the
browser's **IndexedDB**. `.docx` files are converted client-side with
mammoth; PDFs preview in an embedded viewer. **Export manifest** downloads a
`library-manifest.json` you can commit back to the repository to share the
curation; **Import manifest** merges one in (blob payloads stay per-device by
design - re-upload files after importing on another machine).

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | Vite dev server with HMR |
| `npm run build` | `vite build` + SPA fallback (`404.html`) |
| `npm run preview` | Preview the production build |
| `npm run typecheck` | `tsc --noEmit` (strict) |
