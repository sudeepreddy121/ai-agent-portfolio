"""
AI Self-Evolving Agent — Automated Workflow Generation & Optimization
Author: Sudeep Reddy (github.com/sudeepreddy121)

Generates multi-step AI workflows from a plain English goal, executes them,
then verifies and iteratively improves the output using a second Gemini model.

Powered entirely by Gemini (free). No OpenAI needed.
"""

import os
import re
import json
import time
import streamlit as st
import google.generativeai as genai

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyBvrneqkae5zJ8g7zwm4bDcs0rMH1w5mOQ")
genai.configure(api_key=GEMINI_API_KEY)

GENERATOR_MODEL  = "gemini-2.0-flash"    # fast — generates workflow plan + executes steps
VERIFIER_MODEL   = "gemini-2.5-flash"    # stronger — verifies quality, suggests improvements
MAX_ITERATIONS   = 3                     # max self-improvement loops

# ---------------------------------------------------------------------------
# Core agent functions
# ---------------------------------------------------------------------------

def call_gemini(model_name: str, prompt: str, temperature: float = 0.7) -> str:
    """Single Gemini call, returns text."""
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(temperature=temperature),
    )
    return response.text.strip()


def generate_workflow(goal: str) -> list[dict]:
    """Step 1: Generator creates a structured multi-step workflow plan."""
    prompt = f"""You are an expert AI workflow architect.

Given this goal: "{goal}"

Design a step-by-step workflow to achieve it. Each step should be a discrete, executable task.

Return ONLY valid JSON (no markdown), like:
[
  {{"step": 1, "name": "Step Name", "description": "What to do", "expected_output": "What success looks like"}},
  {{"step": 2, "name": "...", "description": "...", "expected_output": "..."}}
]

Keep it to 3-5 steps. Be specific and actionable."""

    raw = call_gemini(GENERATOR_MODEL, prompt, temperature=0.5)
    try:
        start = raw.find("[")
        end = raw.rfind("]") + 1
        return json.loads(raw[start:end])
    except Exception:
        return [{"step": 1, "name": "Direct Execution", "description": goal, "expected_output": "Goal achieved"}]


def execute_step(step: dict, goal: str, context: str) -> str:
    """Step 2: Generator executes each workflow step."""
    prompt = f"""You are an AI agent executing step {step['step']} of a workflow.

Overall Goal: {goal}
Previous context: {context[:1000] if context else "None yet"}

Current Step: {step['name']}
Description: {step['description']}
Expected Output: {step['expected_output']}

Execute this step thoroughly. Provide detailed, high-quality output.
If this is a code step, write complete, working code with comments."""

    return call_gemini(GENERATOR_MODEL, prompt, temperature=0.7)


def verify_and_improve(goal: str, workflow: list[dict], outputs: list[str], iteration: int) -> dict:
    """Step 3: Verifier reviews all outputs and suggests improvements."""
    combined = "\n\n".join([
        f"=== Step {w['step']}: {w['name']} ===\n{o}"
        for w, o in zip(workflow, outputs)
    ])

    prompt = f"""You are a critical AI verifier reviewing workflow outputs.

Goal: "{goal}"
Iteration: {iteration}/{MAX_ITERATIONS}

Workflow outputs:
{combined[:3000]}

Evaluate:
1. Does the output fully achieve the goal? (score 0-100)
2. What are the main weaknesses or gaps?
3. What specific improvements would raise the score?
4. Is another iteration needed, or is this good enough (score >= 80)?

Return ONLY valid JSON:
{{
  "quality_score": 75,
  "goal_achieved": false,
  "weaknesses": ["...", "..."],
  "improvements": ["...", "..."],
  "needs_iteration": true,
  "verifier_summary": "..."
}}"""

    raw = call_gemini(VERIFIER_MODEL, prompt, temperature=0.3)
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        return json.loads(raw[start:end])
    except Exception:
        return {
            "quality_score": 70,
            "goal_achieved": False,
            "weaknesses": ["Could not parse verifier output"],
            "improvements": ["Re-run with clearer goal"],
            "needs_iteration": False,
            "verifier_summary": raw[:500],
        }


def apply_improvements(goal: str, workflow: list[dict], outputs: list[str], feedback: dict) -> list[str]:
    """Step 4: Generator applies verifier feedback to improve outputs."""
    improvements_text = "\n".join(f"- {i}" for i in feedback.get("improvements", []))
    combined = "\n\n".join([
        f"Step {w['step']}: {w['name']}\n{o}"
        for w, o in zip(workflow, outputs)
    ])

    prompt = f"""You are an AI agent improving your previous work based on expert feedback.

Goal: "{goal}"

Previous outputs:
{combined[:2000]}

Verifier score: {feedback.get('quality_score', 0)}/100
Required improvements:
{improvements_text}

Rewrite and improve the outputs to address all weaknesses. Be thorough and specific."""

    improved = call_gemini(GENERATOR_MODEL, prompt, temperature=0.6)
    return [improved]  # single improved output replaces all steps


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="AI Self-Evolving Agent", page_icon="🧬", layout="wide")
    st.title("🧬 AI Self-Evolving Agent")
    st.caption(
        "Generates, executes, and iteratively self-improves workflows | by [sudeepreddy121](https://github.com/sudeepreddy121)"
    )

    st.markdown("""
    **How it works:**
    1. **Generator** (Gemini Flash) designs a multi-step workflow plan
    2. **Generator** executes each step
    3. **Verifier** (Gemini 2.5) scores quality and identifies gaps
    4. **Generator** applies feedback → loop until score ≥ 80 or max iterations
    """)

    st.markdown("---")
    goal = st.text_area(
        "Enter your goal",
        placeholder="e.g. Write a Python ETL pipeline that reads CSV files, validates schema, and loads to SQLite",
        height=100,
    )

    col1, col2 = st.columns([2, 1])
    with col2:
        max_iter = st.slider("Max self-improvement iterations", 1, MAX_ITERATIONS, 2)

    if st.button("Start Self-Evolving Workflow", type="primary") and goal:
        progress_bar = st.progress(0, "Initializing...")
        log_area = st.empty()
        logs = []

        def log(msg: str):
            logs.append(msg)
            log_area.markdown("\n".join(logs))

        # ---- Step 1: Generate workflow plan ----
        progress_bar.progress(10, "Generating workflow plan...")
        log("**[Generator]** Designing workflow...")
        workflow = generate_workflow(goal)
        log(f"**[Generator]** Created {len(workflow)}-step plan")

        with st.expander("Workflow Plan", expanded=True):
            for step in workflow:
                st.markdown(f"**Step {step['step']}: {step['name']}**")
                st.markdown(f"- {step['description']}")
                st.markdown(f"- Expected: _{step['expected_output']}_")

        # ---- Step 2: Execute each step ----
        outputs = []
        context = ""
        for i, step in enumerate(workflow):
            pct = 10 + int(40 * (i + 1) / len(workflow))
            progress_bar.progress(pct, f"Executing step {step['step']}: {step['name']}...")
            log(f"**[Generator]** Executing step {step['step']}: {step['name']}...")
            output = execute_step(step, goal, context)
            outputs.append(output)
            context += f"\nStep {step['step']} output: {output[:500]}"
            log(f"**[Generator]** Step {step['step']} complete.")

        # ---- Step 3+4: Verify and self-improve ----
        iteration = 0
        final_score = 0
        feedback = {}

        for iteration in range(1, max_iter + 1):
            progress_bar.progress(55 + int(30 * iteration / max_iter), f"Verifying (iteration {iteration})...")
            log(f"**[Verifier]** Reviewing outputs (iteration {iteration}/{max_iter})...")
            feedback = verify_and_improve(goal, workflow, outputs, iteration)
            final_score = feedback.get("quality_score", 0)
            log(f"**[Verifier]** Score: {final_score}/100 | Goal achieved: {feedback.get('goal_achieved')}")

            if final_score >= 80 or not feedback.get("needs_iteration") or iteration == max_iter:
                log(f"**[Verifier]** {'Goal achieved!' if final_score >= 80 else 'Max iterations reached.'}")
                break

            log(f"**[Generator]** Applying improvements...")
            outputs = apply_improvements(goal, workflow, outputs, feedback)
            log(f"**[Generator]** Improvements applied.")

        progress_bar.progress(100, "Complete!")

        # ---- Final output ----
        st.markdown("---")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Final Quality Score", f"{final_score}/100")
        col_b.metric("Iterations Used", f"{iteration}/{max_iter}")
        col_c.metric("Goal Achieved", "Yes" if feedback.get("goal_achieved") else "No")

        st.subheader("Final Output")
        for i, (step, output) in enumerate(zip(workflow, outputs)):
            with st.expander(f"Step {step.get('step', i+1)}: {step.get('name', 'Output')}", expanded=(i == 0)):
                st.markdown(output)

        if feedback.get("verifier_summary"):
            st.info(f"**Verifier Summary:** {feedback['verifier_summary']}")

        if feedback.get("weaknesses"):
            with st.expander("Remaining Weaknesses"):
                for w in feedback["weaknesses"]:
                    st.markdown(f"- {w}")


if __name__ == "__main__":
    main()
