"""
Multi-Agent AI Researcher
Author: Sudeep Reddy (github.com/sudeepreddy121)

Orchestrates 3 specialized agents to research any topic using HackerNews
and the web, producing a structured report with citations.

Uses Gemini (free) via the agno framework.
"""

import os
import streamlit as st
from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools.hackernews import HackerNewsTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.newspaper4k import Newspaper4kTools
from agno.team import Team

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyBvrneqkae5zJ8g7zwm4bDcs0rMH1w5mOQ")
MODEL = "gemini-2.0-flash"


def build_research_team() -> Team:
    hn_researcher = Agent(
        name="HackerNews Researcher",
        model=Gemini(id=MODEL, api_key=GEMINI_API_KEY),
        tools=[HackerNewsTools()],
        description="Expert at finding trending technical discussions on HackerNews.",
        instructions=[
            "Search HackerNews for stories related to the user's query.",
            "Return the top 5 stories with titles, URLs, and point counts.",
            "Focus on recent, highly-upvoted stories.",
        ],
    )

    web_searcher = Agent(
        name="Web Searcher",
        model=Gemini(id=MODEL, api_key=GEMINI_API_KEY),
        tools=[DuckDuckGoTools()],
        description="Expert at finding relevant web resources on any topic.",
        instructions=[
            "Search the web for the most relevant and authoritative sources.",
            "Prioritize official docs, reputable blogs, and recent articles.",
            "Return top 5 URLs with brief descriptions.",
        ],
    )

    article_reader = Agent(
        name="Article Reader",
        model=Gemini(id=MODEL, api_key=GEMINI_API_KEY),
        tools=[Newspaper4kTools()],
        description="Expert at extracting and summarizing content from web pages.",
        instructions=[
            "Read the provided URLs and extract key information.",
            "Summarize each article in 2-3 sentences.",
            "Highlight the most actionable insights.",
        ],
    )

    team = Team(
        name="Research Team",
        agents=[hn_researcher, web_searcher, article_reader],
        model=Gemini(id="gemini-2.5-flash", api_key=GEMINI_API_KEY),
        description="A coordinated research team that investigates topics comprehensively.",
        instructions=[
            "Coordinate the team to research the user's query thoroughly.",
            "Step 1: Ask HackerNews Researcher to find relevant HN stories.",
            "Step 2: Ask Article Reader to read the top story links.",
            "Step 3: Ask Web Searcher to find additional sources.",
            "Step 4: Synthesize everything into a structured report.",
            "Format the final report with: ## Summary, ## Key Findings, ## Sources, ## Action Items.",
        ],
        show_members_responses=True,
    )
    return team


def main():
    st.set_page_config(page_title="Multi-Agent Researcher", page_icon="🔬", layout="wide")
    st.title("🔬 Multi-Agent AI Researcher")
    st.caption(
        "3 specialized agents collaborate to research any topic | by [sudeepreddy121](https://github.com/sudeepreddy121)"
    )

    st.markdown("""
    **Agents:** HackerNews Researcher → Article Reader → Web Searcher → Synthesis
    """)

    query = st.text_input(
        "What do you want to research?",
        placeholder="e.g. Apache Iceberg vs Delta Lake for data lakes",
    )

    if st.button("Start Research", type="primary") and query:
        with st.spinner("Research team is working..."):
            team = build_research_team()
            response = team.run(query)

        st.markdown("---")
        st.subheader("Research Report")
        st.markdown(response.content)


if __name__ == "__main__":
    main()
