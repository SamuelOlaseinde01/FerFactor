import os
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from FerFactor import app

MAX_MESSAGES_PER_SESSION = 20

st.set_page_config(page_title="Fer Factor Assistant", page_icon="🎮", layout="centered")

st.title("🎮 Fer Factor Assistant")
st.caption("Ask anything about Fer Factor's games, prototypes, or studio.")

# Optional password gate (active only if APP_PASSWORD is set in env/secrets)
app_password = os.getenv("APP_PASSWORD")
if app_password:
    if not st.session_state.get("authenticated"):
        pwd = st.text_input("Access code", type="password")
        if pwd == app_password:
            st.session_state.authenticated = True
            st.rerun()
        elif pwd:
            st.error("Incorrect access code.")
        st.stop()

with st.sidebar:
    st.header("Options")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new user input
if len(st.session_state.messages) >= MAX_MESSAGES_PER_SESSION:
    st.info("Session message limit reached. Click **Clear chat** in the sidebar to start a new session.")
elif prompt := st.chat_input("Ask about Fer Factor..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Convert session history to LangChain messages
    lc_messages = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        reply = ""
        with st.status("Thinking...", expanded=True) as status:
            for event in app.stream({"messages": lc_messages}, stream_mode="updates"):
                for node_name, node_output in event.items():
                    last_msg = node_output["messages"][-1]
                    if node_name == "our_agent":
                        if getattr(last_msg, "tool_calls", None):
                            for tc in last_msg.tool_calls:
                                query = tc.get("args", {}).get("query", "")
                                st.write(f"🔍 Searching knowledge base: `{query}`")
                        else:
                            reply = last_msg.text if hasattr(last_msg, "text") else last_msg.content
                            if isinstance(reply, list):
                                reply = "".join(
                                    part.get("text", "") if isinstance(part, dict) else str(part)
                                    for part in reply
                                )
                    elif node_name == "tool_node":
                        st.write("📄 Retrieved relevant chunks.")
            status.update(label="Done", state="complete", expanded=False)

        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
