# AI Financial Coach — Multi-Agent Personal Finance Advisor

> Three specialized AI agents coordinate to analyze your finances, build a savings strategy, and create a debt payoff plan — all powered by Gemini (free).

Built by **[Sudeep Reddy](https://github.com/sudeepreddy121)** | Senior Data Engineer

---

## Agent Pipeline

```
User Data (CSV or manual)
        │
        ▼
[Budget Analysis Agent]   ──▶  Spending breakdown, 50/30/20 rule, reduction opportunities
        │
        ▼
[Savings Strategy Agent]  ──▶  Emergency fund target, monthly savings buckets
        │
        ▼
[Debt Reduction Agent]    ──▶  Avalanche vs Snowball payoff plans, interest savings
        │
        ▼
Interactive Dashboard (Streamlit + Plotly charts)
```

## Features

- Upload CSV transactions (`Date`, `Category`, `Amount`) or enter data manually
- Budget breakdown pie chart by category
- 50/30/20 rule assessment (needs / wants / savings)
- Emergency fund timeline with savings bucket allocation
- Side-by-side avalanche vs snowball debt payoff comparison
- All data stays local — nothing stored beyond Gemini API calls

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here   # free at aistudio.google.com
streamlit run app.py
```

## Tech Stack

`Python` `Google ADK` `Gemini 2.0 Flash` `Streamlit` `Plotly` `pandas`
