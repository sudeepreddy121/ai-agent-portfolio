# Multi-Agent AI Researcher

> Orchestrates 3 specialized AI agents to research any topic — pulling from HackerNews, the open web, and article content — producing a structured report with citations.

Built by **[Sudeep Reddy](https://github.com/sudeepreddy121)** | Senior Data Engineer

---

## How It Works

```
User Query
    │
    ▼
[HackerNews Researcher] ──▶ Top HN stories + links
[Article Reader]        ──▶ Extracted content from URLs
[Web Searcher]          ──▶ Broader web context
    │
    ▼
[Team Lead Agent] ──▶ Synthesized report (Summary / Key Findings / Sources / Actions)
```

## Agents

| Agent | Tools | Role |
|-------|-------|------|
| HackerNews Researcher | `HackerNewsTools` | Find trending discussions |
| Article Reader | `Newspaper4kTools` | Extract full article content |
| Web Searcher | `DuckDuckGoTools` | Broaden context |
| Team Lead | Gemini 2.5 Flash | Synthesize final report |

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here   # free at aistudio.google.com
streamlit run app.py
```

## Example Queries

- "Apache Iceberg vs Delta Lake for large-scale data pipelines"
- "dbt best practices for data modeling in 2025"
- "Rust adoption in data engineering tools"
- "Multi-agent frameworks comparison: agno vs LangGraph vs CrewAI"

## Tech Stack

`Python` `agno` `Gemini API` `Streamlit` `DuckDuckGo` `HackerNews API` `newspaper4k`
