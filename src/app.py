import streamlit as st

from query import (
    search_documents,
    build_context,
    generate_answer
)

st.set_page_config(
    page_title="Document Q&A Bot",
    page_icon="📚"
)

st.title("📚 Document Q&A Bot")

st.write(
    "Ask questions about the uploaded documents."
)

question = st.text_input(
    "Enter your question:"
)

if st.button("Ask"):

    if question.strip():

        with st.spinner("Searching documents..."):

            results = search_documents(
                question
            )

            context = build_context(
                results
            )

            answer = generate_answer(
                question,
                context
            )

        st.subheader("Answer")

        st.write(answer)

    else:
        st.warning(
            "Please enter a question."
        )