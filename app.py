"""
Code Interpreter Agent — Streamlit UI
----------------------------------------
Upload a CSV → ask data questions in plain English → get answers!
The AI writes Python code, runs it, and returns the result.
"""

import os
import tempfile
import streamlit as st
import pandas as pd
from agent import build_agent, run_query

st.set_page_config(page_title="📊 Data Agent", page_icon="📊")

# --- API Key Setup ---
def setup_api_key():
    st.sidebar.title("🔑 API Configuration")
    
    # Try loading from .env file in current or parent directory
    for path in [".env", "../.env"]:
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    for line in f:
                        line_stripped = line.strip()
                        if line_stripped.startswith("OPENAI_API_KEY="):
                            key = line_stripped.split("=", 1)[1].strip().strip('"').strip("'")
                            if key and key != "sk-...":
                                os.environ["OPENAI_API_KEY"] = key
                        elif line_stripped.startswith("GEMINI_API_KEY=") or line_stripped.startswith("GOOGLE_API_KEY="):
                            key = line_stripped.split("=", 1)[1].strip().strip('"').strip("'")
                            if key and not key.startswith("your-"):
                                os.environ["GEMINI_API_KEY"] = key
                                os.environ["GOOGLE_API_KEY"] = key
            except Exception:
                pass

    provider = st.sidebar.selectbox(
        "LLM Provider",
        ["Google Gemini", "OpenAI"],
        key="llm_provider_select"
    )
    st.session_state.llm_provider = provider

    if provider == "OpenAI":
        env_key = os.environ.get("OPENAI_API_KEY", "")
        has_env_key = env_key and env_key != "sk-..."
        
        if "openai_api_key" in st.session_state and st.session_state.openai_api_key:
            os.environ["OPENAI_API_KEY"] = st.session_state.openai_api_key
            st.sidebar.success("🔑 OpenAI API Key is active (from user input).")
            if st.sidebar.button("Clear Saved Key"):
                st.session_state.openai_api_key = ""
                if "openai_api_key_input" in st.session_state:
                    st.session_state.openai_api_key_input = ""
                st.rerun()
            return True
            
        if not has_env_key:
            st.sidebar.warning("⚠️ OpenAI API key is missing or set to placeholder.")
            user_key = st.sidebar.text_input("Enter OpenAI API Key", type="password", key="openai_api_key_input")
            if user_key:
                st.session_state.openai_api_key = user_key
                os.environ["OPENAI_API_KEY"] = user_key
                st.rerun()
                return True
            else:
                st.warning("👈 Please enter a valid OpenAI API key in the sidebar to proceed.")
                st.stop()
                return False
        else:
            st.sidebar.success("🔑 OpenAI API Key is active.")
            override_key = st.sidebar.text_input("Override OpenAI Key (optional)", type="password", key="openai_api_key_override")
            if override_key:
                st.session_state.openai_api_key = override_key
                os.environ["OPENAI_API_KEY"] = override_key
                st.rerun()
            return True
            
    elif provider == "Google Gemini":
        env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        has_env_key = env_key and not env_key.startswith("your-")
        
        if "gemini_api_key" in st.session_state and st.session_state.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = st.session_state.gemini_api_key
            os.environ["GOOGLE_API_KEY"] = st.session_state.gemini_api_key
            st.sidebar.success("🔑 Gemini API Key is active (from user input).")
            if st.sidebar.button("Clear Saved Key"):
                st.session_state.gemini_api_key = ""
                if "gemini_api_key_input" in st.session_state:
                    st.session_state.gemini_api_key_input = ""
                st.rerun()
            return True
            
        if not has_env_key:
            st.sidebar.warning("⚠️ Gemini API key is missing.")
            user_key = st.sidebar.text_input("Enter Gemini API Key", type="password", key="gemini_api_key_input")
            if user_key:
                st.session_state.gemini_api_key = user_key
                os.environ["GEMINI_API_KEY"] = user_key
                os.environ["GOOGLE_API_KEY"] = user_key
                st.rerun()
                return True
            else:
                st.info("💡 You can get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).")
                st.warning("👈 Please enter a valid Gemini API key in the sidebar to proceed.")
                st.stop()
                return False
        else:
            st.sidebar.success("🔑 Gemini API Key is active.")
            override_key = st.sidebar.text_input("Override Gemini Key (optional)", type="password", key="gemini_api_key_override")
            if override_key:
                st.session_state.gemini_api_key = override_key
                os.environ["GEMINI_API_KEY"] = override_key
                os.environ["GOOGLE_API_KEY"] = override_key
                st.rerun()
            return True

setup_api_key()

# --- Monitor Provider Changes ---
if "current_provider" not in st.session_state:
    st.session_state.current_provider = st.session_state.llm_provider

if st.session_state.current_provider != st.session_state.llm_provider:
    st.session_state.current_provider = st.session_state.llm_provider
    st.session_state.agent = None
    if "agent_file" in st.session_state:
        del st.session_state.agent_file

st.title("📊 CSV Data Agent")
st.write("Upload a CSV file and ask questions about it in plain English.")

# Safety disclaimer — always good practice when running AI-generated code!
st.warning(
    "⚠️ **Note:** This app runs AI-generated Python code. "
    "Only use it with trusted data files in a controlled environment."
)

# --- CSV file uploader ---
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    # Read the CSV for the preview (doesn't need the agent yet)
    df_preview = pd.read_csv(uploaded_file)

    st.write("### 👀 Data Preview")
    st.dataframe(df_preview.head())  # show first 5 rows
    st.write(f"📐 Shape: {df_preview.shape[0]} rows × {df_preview.shape[1]} columns")

    # Build the agent only once per uploaded file
    if "agent" not in st.session_state or st.session_state.agent_file != uploaded_file.name:
        with st.spinner("🔧 Building data agent..."):
            # Save to a temp file so pandas can read it from disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                uploaded_file.seek(0)  # rewind after the preview read
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            st.session_state.agent = build_agent(tmp_path, provider=st.session_state.llm_provider)
            st.session_state.agent_file = uploaded_file.name
            os.unlink(tmp_path)  # clean up temp file

        st.success("✅ Agent ready!")

    # --- Question input ---
    question = st.text_input(
        "💬 Ask a question about your data",
        placeholder="e.g. What is the average age? Which city has the most orders?",
    )

    if question:
        with st.spinner("🤖 Agent is thinking and writing code..."):
            answer = run_query(st.session_state.agent, question)

        st.success(f"**Answer:** {answer}")

        # Show agent's step-by-step reasoning
        with st.expander("🔍 See agent reasoning"):
            st.write(
                "The agent's reasoning steps are printed in your **terminal** "
                "(because `verbose=True` in agent.py). "
                "Check the terminal window where you ran `streamlit run app.py`."
            )
