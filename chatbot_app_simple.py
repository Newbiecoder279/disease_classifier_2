# chatbot_app_simple.py
import streamlit as st 
from integrated_pipeline_simple import get_disease_and_treatments

st.set_page_config(page_title="Disease Chatbot", page_icon="💊")

st.title("💊 Disease Diagnosis Chatbot (Direct Integration)")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).markdown(msg["content"])

if prompt := st.chat_input("Describe your symptoms..."):
    # user message
    st.session_state["messages"].append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    # run pipeline directly
    result = get_disease_and_treatments(prompt, top_k=3)
    reply = "Here are possible conditions:\n\n"
    for r in result["results"]:
        reply += f"**Disease:** {r['disease']} (confidence {r['confidence']:.2f})\n\n"
        reply += f"**Treatments/info:** {r['info']}\n\n---\n\n"

    st.session_state["messages"].append({"role": "assistant", "content": reply})
    st.chat_message("assistant").markdown(reply)
