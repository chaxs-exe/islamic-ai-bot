import streamlit as st
from rag import IslamRAG

st.set_page_config(page_title="Islam Q&A Bot", layout="centered")
st.title("Islam Q&A Chatbot")
st.caption("Answers from Quran & Hadith")
st.info("For religious rulings, consult a qualified scholar.")

@st.cache_resource
def get_rag():
    return IslamRAG()

rag = get_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching sources..."):
            answer, sources = rag.answer(prompt)
            st.markdown(answer)

            with st.expander("Sources"):
                for s in sources:
                    st.caption(f"**{s['source']}**")
                    st.code(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""), language="text")

    st.session_state.messages.append({"role": "assistant", "content": answer})