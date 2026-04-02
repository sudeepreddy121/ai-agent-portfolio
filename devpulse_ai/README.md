# DevPulse AI — Multi-Agent Signal Intelligence

> A production-style multi-agent pipeline that aggregates technical signals from GitHub, ArXiv, HackerNews, and HuggingFace, scores them for relevance, assesses risks, and generates an actionable developer digest.

Built by **[Sudeep Reddy](https://github.com/sudeepreddy121)** | Senior Data Engineer

---

## Architecture

```
Sources (deterministic)      Agents (AI reasoning)         Output
─────────────────────────    ──────────────────────────    ──────────────
GitHub Trending       ┐
ArXiv (cs.AI)         ├──▶  Relevance Agent (0-100) ──┐
HackerNews Top        │                                ├──▶  Synthesis Agent ──▶ Digest
HuggingFace Trending  ┘      Risk Agent (low/med/high) ┘
```

**Key design principle:** Data collection is a deterministic utility. Agents are deployed only where judgment is genuinely needed (relevance scoring, risk assessment, synthesis).

## Models Used

| Agent | Model | Why |
|-------|-------|-----|
| Relevance scoring | `gemini-2.0-flash` | Fast, cost-efficient classification |
| Risk assessment | `gemini-2.0-flash` | Fast, cost-efficient classification |
| Digest synthesis | `gemini-2.5-flash` | Stronger reasoning for final output |

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here   # free at aistudio.google.com
streamlit run app.py
```

## Features

- Collects up to 30 deduplicated signals across 4 sources
- Relevance scored 0-100 with reasoning per signal
- Risk flagged as low / medium / high with explanation
- Executive digest structured for senior engineers
- Full Streamlit UI with expandable signal cards

## Tech Stack

`Python` `agno` `Gemini API` `Streamlit` `httpx` `feedparser`
