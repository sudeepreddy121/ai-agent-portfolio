# AI Self-Evolving Agent

> Generates a multi-step workflow from a plain English goal, executes each step, then uses a stronger AI verifier to score quality and iteratively improve the output — automatically.

Built by **[Sudeep Reddy](https://github.com/sudeepreddy121)** | Senior Data Engineer

---

## How It Works

```
User Goal (plain English)
        │
        ▼
[Generator: Gemini Flash]  ──▶  Multi-step workflow plan (3-5 steps)
        │
        ▼
[Generator: Gemini Flash]  ──▶  Execute each step → collect outputs
        │
        ▼
[Verifier: Gemini 2.5]     ──▶  Score quality (0-100), identify gaps, suggest improvements
        │
        ├── score >= 80?  ──▶  Done ✓
        │
        └── score < 80?   ──▶  [Generator] applies improvements ──▶  loop back
```

## Key Concept: Two-Model Architecture

| Role | Model | Responsibility |
|------|-------|----------------|
| Generator | `gemini-2.0-flash` | Fast workflow design + step execution + applying fixes |
| Verifier | `gemini-2.5-flash` | Critical quality review, gap identification, scoring |

This mirrors how software teams work: one person builds, another reviews.

## Example Goals

- `"Write a Python ETL pipeline that reads CSV files, validates schema, and loads to SQLite"`
- `"Design a data model for a ride-sharing app with normalization to 3NF"`
- `"Build a REST API spec for a job board with auth, search, and pagination"`
- `"Create a dbt data transformation pipeline for e-commerce sales analytics"`

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here   # free at aistudio.google.com
streamlit run app.py
```

## Tech Stack

`Python` `Gemini 2.0 Flash` `Gemini 2.5 Flash` `Streamlit` — **Zero paid APIs**
