import streamlit as st
from rag_engine import AgriRAGEngine

st.set_page_config(page_title="AgriAware AI", page_icon="🌾", layout="centered")

st.title("🌾 AgriAware AI")
st.caption("Educational Assistant for Crop Cycles & Farming Processes (Informational Only)")

# Initialize RAG Engine once
@st.cache_resource
def load_engine():
    return AgriRAGEngine()

engine = load_engine()

# Sidebar with scope notice and quick test queries
with st.sidebar:
    st.header("About This Bot")
    st.info(
        "This bot explains **sowing, crop growth, irrigation, harvesting, and storage** "
        "in simple language.\n\n"
        "⚠️ **Not Supported:** Fertilizer advice, pest/disease treatments, or yield forecasts."
    )
    st.subheader("Quick Questions")
    sample_queries = [
        "Explain crop growth stages",
        "What is irrigation cycle?",
        "Explain harvesting process",
        "What are basic storage practices?"
    ]
    for q in sample_queries:
        if st.button(q, use_container_width=True):
            st.session_state["pending_query"] = q

# Chat history state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Reference Context"):
                for src in msg["sources"]:
                    st.caption(f"**{src['source']}**: {src['content']}")

# Handle input (from chat box or sidebar button)
user_input = st.chat_input("Ask about crop cycles, irrigation, harvesting, or storage...")
if "pending_query" in st.session_state:
    user_input = st.session_state.pop("pending_query")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching farming guides..."):
            answer, sources = engine.answer_query(user_input)
            st.markdown(answer)
            if sources:
                with st.expander("View Reference Context"):
                    for src in sources:
                        st.caption(f"**{src['source']}**: {src['content']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })