# Mastering Scikit-Learn - Two-Book Suite, Tutorial Series & Interactive Portal

**Draft Edition** - by **Sean Wong**, Enterprise Architect, AI-Native Full-Stack Developer, and ACTA-certified Technical Trainer (Singapore).

This repository is a complete learning ecosystem for production-grade machine
learning with scikit-learn, built around one honest, reproducible project:
**AttritionGuard**, an employee-attrition prediction service with a leak-free
pipeline, validated API and PSI drift monitoring - every number reproducible
from seed 42 with four commands.

## What is inside

| Deliverable | Where | What you get |
|---|---|---|
| **Book 1 - Main Book** | [`books/main-book.docx`](books/main-book.docx) / [`main-book.pdf`](books/main-book.pdf) | 10 chapters + 4 appendices: architecture, config, leak-free pipelines, classification, regression, tuning, ensembles, unsupervised learning, production, best practices |
| **Book 2 - Companion Workbook** | [`books/companion-workbook.docx`](books/companion-workbook.docx) / [`companion-workbook.pdf`](books/companion-workbook.pdf) | 10 labs with worksheets, debugging challenges, self-assessment rubrics, interactive checklists, and a **complete worked answer key** |
| **Tutorial series** | [`tutorials/`](tutorials/) | 11 standalone Markdown parts (`part-00` ... `part-10`), each in Target / Concept / Implementation / Verification format with expected outputs and troubleshooting tables |
| **Interactive website** | [`website/`](website/) | React 19 + Tailwind + shadcn/ui + React Three Fiber portal: both books and all tutorials readable online, PDF downloads, **Pipeline Quest** 3D game, content uploader, Ctrl-K search |
| **Reference implementation** | [`reference/attritionguard/`](reference/attritionguard/) | The finished, tested system (9 pytest tests green) |
| **Figures & cartoons** | [`assets/figures/`](assets/figures/) | 13 technical figures + 5 expressive cartoons used across the books and site |

## The reference implementation in four commands

```bash
cd reference/attritionguard
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_data.py    # 1,200 synthetic employees, 19.1% attrition
python scripts/train.py            # 5 candidates cross-validated; forest wins; artifact saved
python scripts/evaluate.py         # threshold 0.32; test AUC 0.8045 - seen once
python -m pytest tests/ -q         # 9 passed
```

Optional: `scripts/tune.py` (grid vs randomized), `scripts/regression_demo.py`
(salary line, R2 0.97 + residuals), `scripts/drift_demo.py` (PSI alarms across
three simulated months), and the FastAPI service:

```bash
uvicorn attritionguard.service:app --port 8000
curl -s localhost:8000/health
curl -s localhost:8000/predict -H "Content-Type: application/json" -d '{"age":34,"department":"Engineering","job_level":"Senior","monthly_income":6900,"tenure_months":54,"overtime_hours":11.5,"commute_km":18.0,"engagement_score":58.0,"performance_rating":"Solid"}'
# {"attrition_prediction":1,"attrition_probability":0.7412,"decision_threshold":0.32,"model_version":"attrition-..."}
```

## Run the website locally

```bash
cd website
npm ci          # deterministic (package-lock.json is committed and synced)
npm run dev     # http://localhost:5173
```

Production verification in project-pages mode:

```bash
VITE_BASE=/mastering-scikit-learn/ npm run build
npx serve dist -s
# open http://localhost:3000/mastering-scikit-learn/
```

## Deploy to GitHub Pages

1. Push this repository (or copy **only** `website/` into a fresh repository).
2. Settings -> Pages -> Build and deployment -> **Source: GitHub Actions**.
3. The workflow `.github/workflows/deploy-pages.yml` auto-detects the layout,
   runs `npm ci` with npm caching, injects `VITE_BASE=/<repo-name>/`, builds,
   verifies the SPA fallback, and deploys to
   `https://<user>.github.io/<repo-name>/`.

Blank-page safety is built in: `vite.config.ts` honours `VITE_BASE`,
`BrowserRouter` uses `import.meta.env.BASE_URL`, all seeded content is fetched
through base-aware paths, and the build copies `index.html` to `404.html`.

## Repository structure

```text
mastering-scikit-learn/
|-- README.md                        # this file
|-- books/                           # main-book + companion-workbook (docx + pdf)
|-- tutorials/                       # part-00 ... part-10 (standalone Markdown)
|-- reference/attritionguard/        # runnable system: package, scripts, tests, data, artifacts
|-- website/                         # self-contained SPA (package-lock.json committed)
|-- assets/figures/                  # 18 figures and cartoons
`-- .github/workflows/deploy-pages.yml
```

## The numbers, if you want to check the author

Every figure quoted in the books, workbook, tutorials and website comes from
the seeded run (Python 3.12.16, scikit-learn 1.5.2, seed 42): CV-AUC table
(LR 0.7870 +/- 0.0573 ... forest val 0.7869), test AUC 0.8045, F1 0.50 at
threshold 0.32, PSI month-3 2.887 on overtime, regression MAE 334.6 / R2
0.9703, silhouette peak 0.368 at k=3. Rerun the four commands and they will
match to four decimals.

## Notes

- The employee dataset is **synthetic sample data** generated deterministically
  (`scripts/generate_data.py`) - no real persons are described anywhere.
- Both books are labelled **Draft Edition** on their covers, headers and
  footers; the content is complete and runnable.
- (c) Sean Wong. All rights reserved. Sample code is provided for education.
