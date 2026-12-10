"""Optional natural-language analyst for Analytics Copilot."""
import os
from tools import profile_data

SYSTEM_PROMPT = """You are Analytics Copilot, 
a careful business analytics tutor. Explain only results present in the supplied computed context. 
Connect findings to the stated business question. 
Distinguish association from causation, training fit from holdout prediction, 
and statistical evidence from business importance. Do not invent results. 
Mention relevant limitations such as sample, missing values, 
reference categories, and classification cutoff. Prefer concise, plain language."""


def configured_api_key():
    """Find an OpenAI key without hard-coding it: Streamlit secrets (hosted app),
    then the OPENAI_API_KEY environment variable, then a local .env file."""
    try:
        import streamlit as st
        key = st.secrets.get("OPENAI_API_KEY")
        if key:
            return key
    except Exception:
        pass  # no secrets.toml configured (normal when running locally)
    if os.getenv("OPENAI_API_KEY"):
        return os.getenv("OPENAI_API_KEY")
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_file):
        for line in open(env_file, encoding="utf-8"):
            name, _, value = line.strip().partition("=")
            if name.strip() == "OPENAI_API_KEY" and value.strip():
                return value.strip().strip('"').strip("'")
    return None


def run_agent(question, chat_history, dataframe=None, analysis_context=None, api_key=None):
    """Answer with optional OpenAI API support; otherwise explain app-produced facts locally."""
    context = analysis_context or "No fitted model result is currently selected."
    if dataframe is not None:
        p = profile_data(dataframe)
        context += f"\nDataset: {p['rows']} rows, {p['columns']} columns, {p['missing']} missing cells. Columns: {list(dataframe.columns)}."
    key = api_key or configured_api_key()
    if key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=key)
            messages = [{"role":"system","content":SYSTEM_PROMPT+"\nComputed app context:\n"+context}]
            messages.extend(chat_history[-8:])
            messages.append({"role":"user","content":question})
            response = client.chat.completions.create(model="gpt-4o-mini",messages=messages,temperature=0.2)
            return response.choices[0].message.content or "I couldn't form an answer from the current results."
        except Exception as exc:
            return f"AI service unavailable ({exc.__class__.__name__}). The analysis modules still work; check the API key/network and try again."
    return ("I can explain the analyses and methods in this app, but no OpenAI API key is configured for free-form AI responses. "
            "Use the EDA and model tabs for computed results. I won't guess a result.\n\n"
            f"Current computed context: {context[:2200]}\n\nYour question: {question}\n\n"
            "Interpretation tip: check the outcome definition, reference category, sample size, uncertainty, and holdout metric before making a business decision.")
