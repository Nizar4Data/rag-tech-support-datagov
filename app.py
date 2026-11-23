import streamlit as st
from src.agent import chat_with_support

st.set_page_config(page_title="Data.gov Tier-2 Tech Support", page_icon="🛠️")

st.title("🛠️ SaaS & Python Technical Support Bot")
st.caption("Powered by Gemini 4 Hydrogen & Data.gov Official Documentation (RAG)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Describe your SaaS API or Python error..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Data.gov knowledge base..."):
            reply = chat_with_support(prompt)
            st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
