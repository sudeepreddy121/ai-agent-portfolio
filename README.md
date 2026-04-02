# AI Agent Portfolio — Sudeep Reddy

> Multi-agent AI systems built with Python, Gemini, and modern agent frameworks.
> Senior Data Engineer | 7 years experience | [github.com/sudeepreddy121](https://github.com/sudeepreddy121)

---

## Projects

### 1. [DevPulse AI](./devpulse_ai/) — Multi-Agent Signal Intelligence Pipeline
Aggregates technical signals from GitHub, ArXiv, HackerNews, and HuggingFace. Three agents score relevance, assess risk, and synthesize an actionable digest for developers.

**Stack:** `agno` `Gemini 2.0/2.5 Flash` `Streamlit` `httpx` `feedparser`

---

### 2. [Multi-Agent Researcher](./multi_agent_researcher/) — Coordinated Research Agents
Three specialized agents (HackerNews researcher, web searcher, article reader) collaborate to research any topic and produce a structured report with citations.

**Stack:** `agno` `Gemini 2.0/2.5 Flash` `DuckDuckGo` `newspaper4k` `Streamlit`

---

### 3. [AI Financial Coach](./ai_financial_coach/) — Personal Finance Multi-Agent Advisor
Sequential 3-agent pipeline (Budget Analyst → Savings Strategist → Debt Reducer) that analyzes your finances from CSV or manual input and generates a personalized action plan.

**Stack:** `Google ADK` `Gemini 2.0 Flash` `Streamlit` `Plotly` `pandas`

---

### 4. [AI Self-Evolving Agent](./ai_self_evolving_agent/) — Self-Improving Workflow System
Takes a plain English goal, generates a multi-step workflow, executes it, then uses a verifier model to score quality and iteratively improve outputs until the goal is met.

**Stack:** `Gemini 2.0 Flash` (generator) `Gemini 2.5 Flash` (verifier) `Streamlit`

---

## Setup (all projects)

All projects use **Gemini API (free)** — get your key at [aistudio.google.com](https://aistudio.google.com).

```bash
# Each project has its own requirements.txt
cd <project_folder>
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here
streamlit run app.py
```

## Why These Projects

These agents demonstrate:
- **Multi-agent orchestration** — coordinating specialized agents toward a shared goal
- **Data pipeline thinking** — deterministic collection + AI-powered reasoning (DevPulse)
- **Agent frameworks** — agno, Google ADK, direct Gemini API
- **Practical use cases** — research automation, financial analysis, self-improvement loops
