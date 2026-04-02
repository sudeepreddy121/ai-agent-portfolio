"""
DevPulse AI - Multi-Agent Signal Intelligence Pipeline
Author: Sudeep Reddy (github.com/sudeepreddy121)

Aggregates technical signals from GitHub, ArXiv, HackerNews, Medium, HuggingFace,
scores them for relevance and risk, then synthesizes an actionable developer digest.

Uses Gemini (free) instead of OpenAI. No paid API needed.
"""

import os
import json
import httpx
import feedparser
import streamlit as st
from datetime import datetime, timezone
from agno.agent import Agent
from agno.models.google import Gemini

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyBvrneqkae5zJ8g7zwm4bDcs0rMH1w5mOQ")
FAST_MODEL     = "gemini-2.0-flash"   # relevance + risk scoring
STRONG_MODEL   = "gemini-2.5-flash"   # synthesis / final digest
MAX_SIGNALS    = 30

# ---------------------------------------------------------------------------
# Adapters (deterministic - no AI, pure HTTP)
# ---------------------------------------------------------------------------

def fetch_github_trending(limit: int = 6) -> list[dict]:
    """Top trending repos from GitHub's public explore feed."""
    url = "https://api.github.com/search/repositories?q=stars:%3E100+pushed:%3E2024-01-01&sort=stars&order=desc&per_page=6"
    try:
        r = httpx.get(url, timeout=10, headers={"Accept": "application/vnd.github+json"})
        items = r.json().get("items", [])[:limit]
        return [
            {
                "source": "GitHub",
                "title": i["full_name"],
                "summary": (i.get("description") or "")[:200],
                "url": i["html_url"],
                "stars": i.get("stargazers_count", 0),
                "language": i.get("language", ""),
                "score": 0,
            }
            for i in items
        ]
    except Exception:
        return []


def fetch_arxiv(limit: int = 6) -> list[dict]:
    """Latest AI/ML papers from ArXiv."""
    url = "https://export.arxiv.org/rss/cs.AI"
    feed = feedparser.parse(url)
    results = []
    for entry in feed.entries[:limit]:
        results.append({
            "source": "ArXiv",
            "title": entry.get("title", ""),
            "summary": entry.get("summary", "")[:300],
            "url": entry.get("link", ""),
            "score": 0,
        })
    return results


def fetch_hackernews(limit: int = 6) -> list[dict]:
    """Top HackerNews stories."""
    try:
        top_ids = httpx.get("https://hacker-news.firebaseio.com/v0/topstories.json", timeout=8).json()[:limit]
        results = []
        for sid in top_ids:
            item = httpx.get(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json", timeout=6).json()
            if item and item.get("type") == "story":
                results.append({
                    "source": "HackerNews",
                    "title": item.get("title", ""),
                    "summary": item.get("text", "")[:200] or item.get("url", ""),
                    "url": item.get("url", f"https://news.ycombinator.com/item?id={sid}"),
                    "points": item.get("score", 0),
                    "score": 0,
                })
        return results
    except Exception:
        return []


def fetch_huggingface(limit: int = 6) -> list[dict]:
    """Trending models from HuggingFace Hub."""
    try:
        r = httpx.get(
            "https://huggingface.co/api/models?sort=likes&direction=-1&limit=6",
            timeout=10,
        )
        items = r.json()[:limit]
        return [
            {
                "source": "HuggingFace",
                "title": i.get("modelId", ""),
                "summary": f"Likes: {i.get('likes', 0)} | Pipeline: {i.get('pipeline_tag', 'N/A')}",
                "url": f"https://huggingface.co/{i.get('modelId', '')}",
                "likes": i.get("likes", 0),
                "score": 0,
            }
            for i in items
        ]
    except Exception:
        return []


def collect_all_signals() -> list[dict]:
    """Gather signals from all sources and deduplicate by title."""
    raw = (
        fetch_github_trending()
        + fetch_arxiv()
        + fetch_hackernews()
        + fetch_huggingface()
    )
    seen, unique = set(), []
    for s in raw:
        key = s["title"].lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(s)
    return unique[:MAX_SIGNALS]


# ---------------------------------------------------------------------------
# Agents (AI-powered - only where judgment is needed)
# ---------------------------------------------------------------------------

def build_relevance_agent() -> Agent:
    return Agent(
        model=Gemini(id=FAST_MODEL, api_key=GEMINI_API_KEY),
        description="You score technical signals for relevance to AI/ML developers.",
        instructions=[
            "Given a list of signals (JSON), score each from 0-100 based on novelty, impact, and actionability.",
            "Return ONLY valid JSON: [{\"title\": \"...\", \"relevance\": 80, \"reason\": \"...\"}]",
            "No markdown, no explanation outside the JSON array.",
        ],
    )


def build_risk_agent() -> Agent:
    return Agent(
        model=Gemini(id=FAST_MODEL, api_key=GEMINI_API_KEY),
        description="You identify risks and concerns in technical signals.",
        instructions=[
            "Given a list of signals (JSON), identify risks for each (hype, deprecation, security, adoption barriers).",
            "Return ONLY valid JSON: [{\"title\": \"...\", \"risk_level\": \"low|medium|high\", \"risk_note\": \"...\"}]",
            "No markdown, no explanation outside the JSON array.",
        ],
    )


def build_synthesis_agent() -> Agent:
    return Agent(
        model=Gemini(id=STRONG_MODEL, api_key=GEMINI_API_KEY),
        description="You synthesize developer intelligence into an actionable digest.",
        instructions=[
            "Given scored and risk-assessed signals, produce a concise intelligence report.",
            "Structure: ## Executive Summary, ## Top Signals (top 5), ## Risks to Watch, ## Recommended Actions.",
            "Write for a Senior Data Engineer / ML Engineer audience.",
            "Be opinionated and actionable, not generic.",
        ],
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_relevance_scoring(agent: Agent, signals: list[dict]) -> list[dict]:
    payload = [{"title": s["title"], "summary": s["summary"], "source": s["source"]} for s in signals]
    response = agent.run(json.dumps(payload))
    try:
        scored = json.loads(response.content)
        score_map = {r["title"]: r for r in scored}
        for s in signals:
            match = score_map.get(s["title"], {})
            s["relevance"] = match.get("relevance", 50)
            s["relevance_reason"] = match.get("reason", "")
    except Exception:
        for s in signals:
            s["relevance"] = 50
            s["relevance_reason"] = "Scoring unavailable"
    return signals


def run_risk_assessment(agent: Agent, signals: list[dict]) -> list[dict]:
    payload = [{"title": s["title"], "summary": s["summary"]} for s in signals]
    response = agent.run(json.dumps(payload))
    try:
        risks = json.loads(response.content)
        risk_map = {r["title"]: r for r in risks}
        for s in signals:
            match = risk_map.get(s["title"], {})
            s["risk_level"] = match.get("risk_level", "low")
            s["risk_note"] = match.get("risk_note", "")
    except Exception:
        for s in signals:
            s["risk_level"] = "low"
            s["risk_note"] = ""
    return signals


def run_synthesis(agent: Agent, signals: list[dict]) -> str:
    top = sorted(signals, key=lambda x: x.get("relevance", 0), reverse=True)[:10]
    payload = json.dumps(top, indent=2)
    response = agent.run(f"Synthesize this intelligence digest:\n{payload}")
    return response.content


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="DevPulse AI", page_icon="🔍", layout="wide")
    st.title("🔍 DevPulse AI")
    st.caption("Multi-Agent Signal Intelligence for Developers | by [sudeepreddy121](https://github.com/sudeepreddy121)")

    st.markdown("""
    **Pipeline:** Collect signals → Relevance scoring (Gemini Flash) → Risk assessment (Gemini Flash) → Synthesis (Gemini 2.5)
    """)

    col1, col2 = st.columns([3, 1])
    with col2:
        run = st.button("Run Intelligence Pipeline", type="primary", use_container_width=True)

    if run:
        with st.spinner("Collecting signals from GitHub, ArXiv, HackerNews, HuggingFace..."):
            signals = collect_all_signals()
        st.success(f"Collected {len(signals)} signals")

        relevance_agent = build_relevance_agent()
        risk_agent = build_risk_agent()
        synthesis_agent = build_synthesis_agent()

        with st.spinner("Agent 1/3: Scoring relevance..."):
            signals = run_relevance_scoring(relevance_agent, signals)

        with st.spinner("Agent 2/3: Assessing risks..."):
            signals = run_risk_assessment(risk_agent, signals)

        with st.spinner("Agent 3/3: Synthesizing digest..."):
            digest = run_synthesis(synthesis_agent, signals)

        st.markdown("---")
        st.subheader("Intelligence Digest")
        st.markdown(digest)

        st.markdown("---")
        st.subheader("Scored Signals")
        sorted_signals = sorted(signals, key=lambda x: x.get("relevance", 0), reverse=True)
        for sig in sorted_signals:
            risk_color = {"high": "red", "medium": "orange", "low": "green"}.get(sig.get("risk_level", "low"), "green")
            with st.expander(f"[{sig['source']}] {sig['title']} — Relevance: {sig.get('relevance', '?')}/100"):
                st.markdown(f"**URL:** {sig.get('url', 'N/A')}")
                st.markdown(f"**Summary:** {sig.get('summary', '')}")
                st.markdown(f"**Relevance reason:** {sig.get('relevance_reason', '')}")
                st.markdown(f"**Risk:** :{risk_color}[{sig.get('risk_level', 'low').upper()}] — {sig.get('risk_note', '')}")


if __name__ == "__main__":
    main()
