---
name: colab-streamlit-analytics
description: >-
  End-to-end workflow for building and deploying a Data Analytics & Machine
  Learning web app from Google Colab to GitHub and Streamlit Community Cloud.
  Use when the user wants to analyze a dataset (e.g., from Kaggle) in Colab,
  train a predictive model, build an interactive 4-tab Streamlit dashboard with
  Dark/Light mode, Plus Jakarta Sans + Helvetica typography, modern Material/SVG
  icons, publication-grade Plotly charts, and auto-deploy via GitHub.
---

# Colab -> GitHub -> Streamlit Analytics Workflow

Follow this standardized workflow so every Data Analytics & ML project produces
a consistent, beginner-replicable, publication-grade Streamlit application.

## 1. Repository & GitHub Setup (Colab)
- Store GitHub PAT in Colab Secrets as `GITHUB_TOKEN`.
- Clone public repos without embedding the token in the URL (`https://github.com/<user>/<repo>.git`) and enter with `%cd <repo>` (never `!cd`).
- Always include `.gitignore` (`__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`).
- **Never store the token in `.git/config` or remote URLs.** Keep `origin` clean (`https://github.com/<user>/<repo>.git`) and authenticate `git push` transiently using `git -c http.extraheader="AUTHORIZATION: basic <base64(x-access-token:TOKEN)>" push -u origin main` via Python `subprocess` so the token cannot leak into `.git/config` or error logs.
- If `git push` returns `403 Permission denied`, check that Fine-grained PAT has
  **Repository access** set to the target repo (not read-only public repos) and
  **Contents: Read and write** (or use a Classic PAT with `repo` scope).

## 2. Data Acquisition & EDA
- Prefer `kagglehub.dataset_download("<owner>/<dataset>")` for public Kaggle
  datasets and copy the CSV to `data/`.
- Run structured EDA in Colab: check shape, missing values, duplicates, date
  parsing, key business KPIs, category/segment breakdowns, and 4 interactive
  Plotly EDA charts.

## 3. Predictive Modeling & Safe Deployment
- **Mandatory 4-Layer Data Leakage Audit:** Before model selection, always:
  1. Deduplicate exact rows (`drop_duplicates()`) **before** `train_test_split`.
  2. Check exact feature overlap between `X_train` and `X_test` and report transparently.
  3. Verify no target or post-event derived columns exist in `FEATURES`.
  4. Keep all encoders/scalers inside `sklearn.pipeline.Pipeline` so `.fit()` never touches validation/test data.
- **Multi-Model Benchmark (5-Fold CV):** Compare at least 4–5 diverse candidate models
  (e.g., linear baselines + tree ensembles) using **5-Fold Cross-Validation** alongside
  holdout test metrics, select the best model by CV stability/score, and save the audit
  and comparison results to `models/model_benchmark.json`.
- Check for target scale/outlier distortion (e.g., model ratios/margins like
  `Profit / Sales` and reconstruct `Sales * predicted_margin` when appropriate).
- Evaluate with domain-relevant metrics (R², MAE, RMSE, directional accuracy)
  and visualize Feature Importance.
- Save models with `joblib.dump(model, "models/<name>.joblib", compress=3)` and
  bound tree depth/estimators so files stay well under GitHub's 100 MB limit.
- In `app.py`, wrap `joblib.load(...)` inside `@st.cache_resource` with an
  automatic lightweight retrain fallback in case Streamlit Cloud has a different
  `scikit-learn` version.

## 4. Streamlit App Architecture (4-Tab Storytelling)
Structure `app.py` into 4 progressive, beginner-friendly tabs:
1. **Ringkasan & EDA:** Dataset overview, data quality KPIs, Key Insights card,
   clean HTML summary tables, and collapsible `st.expander` with EDA code.
2. **Dashboard Analitik:** Sidebar filters, 4 KPI cards, 4 upgraded Plotly
   charts, and collapsible visualization code.
3. **Modeling & Simulator:** Modeling strategy, evaluation metrics (5-Fold CV +
   Holdout Test), **Data Leakage Audit** explanation card + 4-row status table,
   **Multi-Model Comparison** Plotly chart (CV ± Std vs Test) + clean HTML
   benchmark table, Feature Importance chart, collapsible training/audit code,
   interactive prediction simulator, an aligned KPI-style status card (matching
   `st.metric` height, padding, border-radius, muted top label, bold status +
   inline SVG icon, and short hint), and sensitivity curve with benchmark/reference
   line.
4. **Data & Cara Replikasi:** Filtered data preview, CSV download button,
   a responsive **Tech Stack & Architecture** card grid, step-by-step beginner
   replication guide (with secure `http.extraheader` push snippet), and
   side-by-side link buttons to **Open in Colab** (if `.ipynb` is in the repo),
   the Replication PDF, and the GitHub repo.
- **Pre-Push Verification:** Smoke-test `app.py` with `streamlit.testing.v1.AppTest`
  across Light Mode, Dark Mode, and Simulator inputs before pushing to GitHub.

## 5. Design System & Light-Mode Contrast Rules
- **Base Config (Mandatory):** Always create `.streamlit/config.toml` with
  `base = "light"` so Light Mode text never turns invisible when the user's
  browser/OS uses Dark Mode.
- **Dark / Light Mode Toggle:** Place a toggle in the sidebar that dynamically
  switches `:root` CSS variables, surfaces, borders, text, dropdowns/popovers,
  sliders, code blocks, custom HTML tables, AND all Plotly chart templates.
- **Typography:** Load Google Font `Plus Jakarta Sans` with fallback
  `'Helvetica Neue', Helvetica, Arial, sans-serif` across UI and Plotly charts
  (keep monospace for code blocks).
- **Modern Icons:** Use Google Material Symbols (`:material/...:`) for tabs,
  sidebar, buttons, and expanders, plus a minimalist inline SVG icon badge in
  the Hero Header (avoid legacy emojis).
- **Plotly Chart Standards (Zero-Overlap Rules):** Every chart must use a shared
  `style_fig()` helper with generous top margin (`t >= 100`), top-anchored bold
  title + muted insight subtitle (`y=0.96, yanchor="top"`), left-aligned
  horizontal legend below the title (`x=0.0, y=1.02`) — or `showlegend=False`
  when X-axis already labels categories (e.g., Box plots). Always add explicit
  Y-axis headroom (`1.15x–1.22x` of max value) and `cliponaxis=False` for direct
  value labels, use semantic colors, place shaded risk-zone labels as bordered
  `add_annotation(...)` badges in clear headroom (avoiding `top right` collisions),
  and include informative custom `hovertemplate`.
- **HTML Safety:** When rendering custom HTML tables/cards with untrusted or
  user-supplied text, escape values with `html.escape()`.

## 6. Optional Documentation PDF
- When requested, generate a beginner-friendly step-by-step replication PDF
  (without AI) using `reportlab`, saved at the repo root and pushed to GitHub,
  as a **single complete guide** (do not split into separate beginner/advanced
  PDFs) starting with **Stage 0** (plain-language overview, step-by-step account
  creation for Google Colab, GitHub, and Streamlit, plus a mini glossary).
- Include the **Open in Colab** quick-start option when the `.ipynb` file is
  present in the repo (after scanning it for leaked secrets).
- Place the credit `Julianda Rosyadi - Antigravity CLI on Colab` **once only**
  in the Page 1 intro/credit block — do not repeat it in page footers or the
  closing box.
- Ensure all git clone/push snippets in the PDF use the same secure
  `http.extraheader` pattern (no token in URLs or `.git/config`).
