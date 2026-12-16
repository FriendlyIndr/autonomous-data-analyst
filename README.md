# Autonomous Data Analyst

An AI-assisted data analysis application that turns a CSV into a structured data-quality review, exploratory analysis, visualizations, and a downloadable report.

## Features

- **Dataset inspection:** dimensions, types, missingness, cardinality, descriptive statistics and duplicate rows.
- **Data quality checks:** missing values, duplicate rows, whitespace issues and constant columns.
- **EDA:** numeric distributions, descriptive statistics, IQR-based outlier screening, category frequencies and Pearson correlations.
- **Visualizations:** numeric histograms and a correlation matrix.
- **SQL explorer:** run read-only SQL against the uploaded dataset using DuckDB (`dataset` is the table name).
- **LangGraph workflow:** explicit inspect → quality → EDA → insights → analyst agent → report stages.
- **LangChain tools:** the optional agent can inspect the dataset, run safe read-only SQL, and compare numeric columns.
- **Report exports:** Markdown and JSON.
- **Privacy-minded execution:** CSV analysis runs locally; the uploaded data is not sent to an LLM unless you explicitly enable the optional Groq integration.

## Architecture

```text
CSV upload
   |
   v
Streamlit UI
   |
   v
LangGraph StateGraph
   ├── Inspect dataset (Pandas)
   ├── Data quality checks (Pandas)
   ├── EDA (Pandas / NumPy)
   ├── Pattern & anomaly detection
   ├── Optional LangChain analyst agent
   │      ├── get_dataset_profile
   │      ├── run_readonly_sql (DuckDB)
   │      └── compare_numeric_columns
   └── Report builder
          ├── Markdown / JSON
          └── Matplotlib charts
```

The deterministic pipeline runs without an LLM key. If Groq is configured, the LangChain agent adds a natural-language interpretation and can call the scoped analysis tools. The SQL tools only accept read-only queries.

## Quick start (Ubuntu / macOS / Windows)

Use Python 3.11 or 3.12 for the smoothest dependency compatibility.

```bash
git clone <your-repository-url>
cd autonomous-data-analyst

# Ubuntu specific pyenv version setup
pyenv local 3.12
$(pyenv which python) -m venv .venv

python -m venv .venv
# Ubuntu / macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
python -m streamlit run app/main.py
```

Open the local Streamlit URL printed in the terminal, upload a CSV, and click **Run autonomous analysis**.

## Enable the AI analyst (optional)

1. Create a Groq API key in your Groq account.
2. Add it to `.env`:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

3. Restart Streamlit.

Without these settings, the app still performs the full statistical workflow and produces reports. Model availability and provider pricing can change; choose a model currently available to your account.

## SQL examples

```sql
SELECT COUNT(*) AS row_count FROM dataset;

SELECT region, COUNT(*) AS records
FROM dataset
GROUP BY region
ORDER BY records DESC;

SELECT AVG(sales) AS average_sales
FROM dataset;
```

Only `SELECT` and `WITH` statements are accepted by the application SQL guard.

## Run tests

```bash
pytest -q
```

## Project structure

```text
autonomous-data-analyst/
├── app/
│   ├── analysis_tools.py
│   ├── config.py
│   ├── main.py
│   ├── pipeline.py
│   └── reporting.py
├── artifacts/
├── tests/
│   └── test_pipeline.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Current limitations / next improvements

- CSV upload is implemented first; persistent database connectors are a natural next iteration.
- Outlier detection is a screening heuristic and may flag valid rare observations.
- Correlation is not causation. Domain context is needed before acting on findings.
- The initial chart set is intentionally generic. Add time-series detection, categorical comparisons and user-selected chart types next.
- For production, add authentication, upload-size limits, background jobs, structured logs, and stronger SQL parsing/isolated execution.

## Portfolio description

**Autonomous Data Analyst | Python, Pandas, LangChain, LangGraph, DuckDB, Streamlit**

Built an AI-assisted analytics application that profiles uploaded datasets, detects data-quality issues, performs exploratory analysis, screens for outliers and correlations, and generates visual reports. Orchestrated the workflow with LangGraph and exposed scoped Pandas/SQL analysis tools to an optional LangChain agent. Added read-only SQL exploration and Markdown/JSON report exports.
