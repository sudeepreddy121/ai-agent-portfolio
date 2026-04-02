"""
AI Financial Coach — Multi-Agent Personal Finance Advisor
Author: Sudeep Reddy (github.com/sudeepreddy121)

Three specialized agents (Budget Analyst, Savings Strategist, Debt Reducer)
coordinate to provide personalized financial guidance based on your data.

Uses Google ADK + Gemini (free). Upload your CSV or enter data manually.
"""

import os
import asyncio
import json
import io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyBvrneqkae5zJ8g7zwm4bDcs0rMH1w5mOQ")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY
MODEL = "gemini-2.0-flash"

APP_NAME = "ai_financial_coach"

# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

BUDGET_AGENT_PROMPT = """You are a certified budget analyst AI.

Analyze the user's financial data and provide:
1. Spending breakdown by category (percentages)
2. Top 3 areas where spending can be reduced
3. Monthly surplus or deficit
4. 50/30/20 rule assessment (needs/wants/savings)

Return structured JSON:
{
  "monthly_income": 0,
  "total_expenses": 0,
  "surplus_deficit": 0,
  "category_breakdown": {"category": amount},
  "reduction_opportunities": [{"category": "", "current": 0, "suggested": 0, "saving": 0}],
  "rule_50_30_20": {"needs_pct": 0, "wants_pct": 0, "savings_pct": 0},
  "summary": "..."
}"""

SAVINGS_AGENT_PROMPT = """You are a certified savings strategist AI.

Based on the budget analysis, provide:
1. Emergency fund recommendation (3-6 months expenses)
2. Monthly savings target
3. Best savings allocation (high-yield savings, index funds, etc.)
4. Timeline to reach 3-month emergency fund

Return structured JSON:
{
  "emergency_fund_target": 0,
  "current_savings_rate_pct": 0,
  "recommended_savings_rate_pct": 0,
  "monthly_savings_amount": 0,
  "months_to_emergency_fund": 0,
  "savings_buckets": [{"name": "", "allocation_pct": 0, "monthly_amount": 0}],
  "summary": "..."
}"""

DEBT_AGENT_PROMPT = """You are a certified debt reduction specialist AI.

Given the financial data, provide:
1. Debt payoff plan (avalanche method — highest interest first)
2. Alternative snowball method (smallest balance first)
3. Estimated payoff date for each method
4. Total interest saved with avalanche vs snowball

Return structured JSON:
{
  "total_debt": 0,
  "avalanche_plan": [{"name": "", "balance": 0, "rate": 0, "monthly_payment": 0, "months_to_payoff": 0}],
  "snowball_plan": [{"name": "", "balance": 0, "rate": 0, "monthly_payment": 0, "months_to_payoff": 0}],
  "avalanche_total_interest": 0,
  "snowball_total_interest": 0,
  "interest_savings_with_avalanche": 0,
  "recommendation": "avalanche|snowball",
  "summary": "..."
}"""


def build_agent_pipeline():
    budget_agent = LlmAgent(
        name="BudgetAnalysisAgent",
        model=MODEL,
        instruction=BUDGET_AGENT_PROMPT,
        description="Analyzes income vs expenses and identifies reduction opportunities",
        output_key="budget_analysis",
    )

    savings_agent = LlmAgent(
        name="SavingsStrategyAgent",
        model=MODEL,
        instruction=SAVINGS_AGENT_PROMPT,
        description="Builds a personalized savings and emergency fund strategy",
        output_key="savings_strategy",
    )

    debt_agent = LlmAgent(
        name="DebtReductionAgent",
        model=MODEL,
        instruction=DEBT_AGENT_PROMPT,
        description="Creates optimized debt payoff plans (avalanche + snowball)",
        output_key="debt_plan",
    )

    pipeline = SequentialAgent(
        name="FinancialCoachPipeline",
        sub_agents=[budget_agent, savings_agent, debt_agent],
        description="Full financial coaching pipeline",
    )
    return pipeline


def parse_json_safely(text: str, default: dict) -> dict:
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
    except Exception:
        pass
    return default


def parse_csv_transactions(df: pd.DataFrame) -> dict:
    df.columns = [c.strip().lower() for c in df.columns]
    expenses_by_category = {}
    for _, row in df.iterrows():
        cat = str(row.get("category", "Other")).strip()
        amt = float(row.get("amount", 0))
        if amt > 0:
            expenses_by_category[cat] = expenses_by_category.get(cat, 0) + amt
    return expenses_by_category


async def run_financial_analysis(user_data: str) -> dict:
    pipeline = build_agent_pipeline()
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=APP_NAME, user_id="user_1", session_id="session_1")
    runner = Runner(agent=pipeline, app_name=APP_NAME, session_service=session_service)

    results = {}
    async for event in runner.run_async(
        user_id="user_1",
        session_id="session_1",
        new_message=types.Content(role="user", parts=[types.Part(text=user_data)]),
    ):
        if event.is_final_response():
            results["final"] = event.content.parts[0].text if event.content.parts else ""
        if hasattr(event, "state_delta"):
            results.update(event.state_delta)

    return results


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="AI Financial Coach", page_icon="💰", layout="wide")
    st.title("💰 AI Financial Coach")
    st.caption(
        "3-agent pipeline: Budget Analysis → Savings Strategy → Debt Reduction | by [sudeepreddy121](https://github.com/sudeepreddy121)"
    )

    # Sidebar
    with st.sidebar:
        st.header("Setup")
        st.markdown("**Gemini API Key**")
        api_key = st.text_input("GEMINI_API_KEY", value=GEMINI_API_KEY[:20] + "...", type="password")
        st.markdown("---")
        st.markdown("**CSV Template**")
        template = pd.DataFrame({
            "Date": ["2025-01-01", "2025-01-05"],
            "Category": ["Rent", "Groceries"],
            "Amount": [1500, 300],
            "Description": ["Monthly rent", "Weekly groceries"],
        })
        st.download_button("Download Template", template.to_csv(index=False), "template.csv", "text/csv")

    tabs = st.tabs(["Manual Entry", "CSV Upload", "About"])

    with tabs[0]:
        st.subheader("Enter Your Financial Information")

        col1, col2 = st.columns(2)
        with col1:
            income = st.number_input("Monthly Income ($)", min_value=0, value=5000, step=100)
        with col2:
            savings = st.number_input("Current Savings ($)", min_value=0, value=2000, step=100)

        st.markdown("**Monthly Expenses**")
        expense_cols = st.columns(3)
        expense_categories = [
            "Housing/Rent", "Food/Groceries", "Transportation",
            "Utilities", "Entertainment", "Healthcare",
            "Subscriptions", "Clothing", "Other",
        ]
        expenses = {}
        for i, cat in enumerate(expense_categories):
            with expense_cols[i % 3]:
                expenses[cat] = st.number_input(cat, min_value=0, value=0, step=50, key=f"exp_{i}")

        st.markdown("**Debts (optional)**")
        debt_cols = st.columns(3)
        debts = []
        for i in range(3):
            with debt_cols[i]:
                name = st.text_input(f"Debt {i+1} Name", key=f"dname_{i}", placeholder=f"e.g. Credit Card {i+1}")
                bal = st.number_input(f"Balance ($)", min_value=0, value=0, key=f"dbal_{i}")
                rate = st.number_input(f"APR (%)", min_value=0.0, value=0.0, key=f"drate_{i}", step=0.1)
                if name and bal > 0:
                    debts.append({"name": name, "balance": bal, "rate": rate})

        if st.button("Analyze My Finances", type="primary"):
            user_data = f"""
Financial Data for Analysis:
- Monthly Income: ${income:,.2f}
- Current Savings: ${savings:,.2f}
- Monthly Expenses: {json.dumps(expenses, indent=2)}
- Total Monthly Expenses: ${sum(expenses.values()):,.2f}
- Debts: {json.dumps(debts, indent=2) if debts else "None reported"}
- Analysis Date: {datetime.now().strftime("%B %Y")}
"""
            with st.spinner("Running 3-agent financial analysis..."):
                try:
                    results = asyncio.run(run_financial_analysis(user_data))
                    display_results(results, income, expenses, debts)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.info("Ensure GOOGLE_API_KEY is set correctly and google-adk is installed.")

    with tabs[1]:
        st.subheader("Upload Transaction CSV")
        st.markdown("CSV must have columns: `Date`, `Category`, `Amount`")
        uploaded = st.file_uploader("Upload CSV", type="csv")
        if uploaded:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(10))
            expenses_from_csv = parse_csv_transactions(df)
            income_csv = st.number_input("Your Monthly Income ($)", min_value=0, value=5000, key="csv_income")
            if st.button("Analyze CSV Data", type="primary"):
                user_data = f"""
Financial Data (from CSV upload):
- Monthly Income: ${income_csv:,.2f}
- Expenses by Category: {json.dumps(expenses_from_csv, indent=2)}
- Total Expenses: ${sum(expenses_from_csv.values()):,.2f}
"""
                with st.spinner("Running 3-agent financial analysis..."):
                    try:
                        results = asyncio.run(run_financial_analysis(user_data))
                        display_results(results, income_csv, expenses_from_csv, [])
                    except Exception as e:
                        st.error(f"Analysis failed: {e}")

    with tabs[2]:
        st.markdown("""
        ## About

        This app demonstrates a **multi-agent AI architecture** for personal finance:

        | Agent | Responsibility |
        |-------|---------------|
        | Budget Analysis Agent | Income vs expenses breakdown, 50/30/20 rule |
        | Savings Strategy Agent | Emergency fund, savings buckets |
        | Debt Reduction Agent | Avalanche vs snowball payoff plans |

        **All data stays local. Nothing is stored or transmitted beyond Gemini API calls.**

        Built with: `Google ADK` · `Gemini 2.0 Flash` · `Streamlit` · `Plotly`
        """)


def display_results(results: dict, income: float, expenses: dict, debts: list):
    budget = parse_json_safely(results.get("budget_analysis", "{}"), {})
    savings_r = parse_json_safely(results.get("savings_strategy", "{}"), {})
    debt_r = parse_json_safely(results.get("debt_plan", "{}"), {})

    st.markdown("---")
    res_tabs = st.tabs(["Budget Analysis", "Savings Strategy", "Debt Reduction"])

    with res_tabs[0]:
        if budget:
            col1, col2, col3 = st.columns(3)
            col1.metric("Monthly Income", f"${budget.get('monthly_income', income):,.0f}")
            col2.metric("Total Expenses", f"${budget.get('total_expenses', sum(expenses.values())):,.0f}")
            surplus = budget.get("surplus_deficit", income - sum(expenses.values()))
            col3.metric("Surplus / Deficit", f"${surplus:,.0f}", delta=f"${surplus:,.0f}")

            breakdown = budget.get("category_breakdown", expenses)
            if breakdown:
                fig = px.pie(
                    values=list(breakdown.values()),
                    names=list(breakdown.keys()),
                    title="Expense Breakdown",
                )
                st.plotly_chart(fig, use_container_width=True)

            if budget.get("summary"):
                st.info(budget["summary"])
        else:
            st.warning("Budget analysis data unavailable.")

    with res_tabs[1]:
        if savings_r:
            col1, col2 = st.columns(2)
            col1.metric("Emergency Fund Target", f"${savings_r.get('emergency_fund_target', 0):,.0f}")
            col2.metric("Monthly Savings Target", f"${savings_r.get('monthly_savings_amount', 0):,.0f}")

            buckets = savings_r.get("savings_buckets", [])
            if buckets:
                fig = px.bar(
                    x=[b["name"] for b in buckets],
                    y=[b["monthly_amount"] for b in buckets],
                    title="Monthly Savings Allocation",
                    labels={"x": "Bucket", "y": "Amount ($)"},
                )
                st.plotly_chart(fig, use_container_width=True)

            if savings_r.get("summary"):
                st.info(savings_r["summary"])
        else:
            st.warning("Savings strategy data unavailable.")

    with res_tabs[2]:
        if debt_r and debt_r.get("total_debt", 0) > 0:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Debt", f"${debt_r.get('total_debt', 0):,.0f}")
            col2.metric("Interest Saved (Avalanche)", f"${debt_r.get('interest_savings_with_avalanche', 0):,.0f}")
            col3.metric("Recommended Method", debt_r.get("recommendation", "avalanche").capitalize())

            if debt_r.get("summary"):
                st.info(debt_r["summary"])
        elif debts:
            st.warning("Debt plan data unavailable.")
        else:
            st.success("No debts reported — great financial health!")


if __name__ == "__main__":
    main()
