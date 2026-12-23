import streamlit as st
import tempfile
import os

from rag import process_pdfs
from agent import get_travel_response


# Page Configuration
st.set_page_config(
    page_title="TravelMate AI",
    page_icon="✈️",
    layout="wide"
)


# Session State
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "messages" not in st.session_state:
    st.session_state.messages = []


# Application Header
st.title("✈️ TravelMate AI")
st.subheader("Smart Travel RAG Assistant")

st.write(
    "Upload multiple travel PDF documents and ask questions "
    "about destinations, hotels, tourism and travel policies."
)

st.divider()


# PDF Upload Section
st.header("📄 Upload Travel Documents")

uploaded_files = st.file_uploader(
    "Select PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# Process PDFs
if st.button("Process PDF Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF document.")

    else:

        file_paths = []

        try:
            with st.spinner("Processing your PDF documents..."):

                for uploaded_file in uploaded_files:

                    temp_file = tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    )

                    temp_file.write(uploaded_file.getvalue())
                    temp_file.close()

                    file_paths.append(temp_file.name)

                retriever = process_pdfs(file_paths)

                st.session_state.retriever = retriever
                st.session_state.pdf_processed = True
                st.session_state.messages = []

            st.success(
                f"{len(uploaded_files)} PDF document(s) processed successfully!"
            )

        except Exception as e:
            st.error(f"PDF Processing Error: {e}")

        finally:
            for file_path in file_paths:
                if os.path.exists(file_path):
                    os.remove(file_path)


st.divider()


# Chat Section
st.header("💬 Chat with Your Travel Documents")

if st.session_state.pdf_processed:

    # Display Previous Messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Question
    question = st.chat_input(
        "Ask anything about your travel PDFs..."
    )

    if question:

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                try:
                    answer = get_travel_response(
                        question,
                        st.session_state.retriever
                    )

                    st.markdown(answer)

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                except Exception as e:
                    st.error(f"Error generating answer: {e}")

else:

    st.info(
        "Please upload and process your travel PDFs before asking questions."
    )


# Sidebar
with st.sidebar:

    st.title("✈️ TravelMate AI")

    st.write("Smart Travel RAG Assistant")

    st.divider()

    st.write("*Features*")

    st.write("📄 Multiple PDF Upload")
    st.write("🔍 Semantic Search")
    st.write("🧠 Groq AI Responses")
    st.write("🤖 LangGraph Agent")
    st.write("🛡️ Guardrails Validation")
    st.write("📊 LangSmith Monitoring")

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()