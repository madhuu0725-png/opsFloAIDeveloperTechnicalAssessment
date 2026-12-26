import os
import streamlit as st

from vector_store import ROOT, build_store, retrieve
from llm_handler import answer


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="RAG Maintenance Assistant",
    page_icon="🛠️",
    layout="wide"
)


# -----------------------------------
# LOAD STREAMLIT SECRETS
# -----------------------------------

try:
    for key in ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass


# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("🛠️ RAG Maintenance Assistant")

st.markdown(
    """
    Welcome to your AI-powered Maintenance Assistant.

    Ask questions about maintenance procedures, equipment,
    troubleshooting, and technical documents.
    """
)

st.divider()


# -----------------------------------
# CHECK DOCUMENTS
# -----------------------------------

documents_folder = ROOT / "documents"
documents = list(documents_folder.glob("*.txt"))

if not documents:
    st.error(
        "No TXT documents found in the documents folder. "
        "Please add your knowledge-base documents to GitHub."
    )
    st.stop()


# -----------------------------------
# BUILD VECTOR STORE ONCE
# -----------------------------------

@st.cache_resource(show_spinner="Loading maintenance knowledge base...")
def get_store():
    return build_store()


try:
    store = get_store()
    st.success("Knowledge base loaded successfully!")
except Exception as error:
    st.error(f"Could not load knowledge base: {error}")
    st.stop()


# -----------------------------------
# QUESTION INPUT
# -----------------------------------

st.subheader("Ask Your Maintenance Question")

question = st.text_area(
    "Enter your question below:",
    placeholder="Example: Why is my industrial pump overheating?",
    height=120
)

ask_button = st.button(
    "🔍 Ask Assistant",
    type="primary",
    use_container_width=True
)


# -----------------------------------
# GENERATE ANSWER
# -----------------------------------

if ask_button:

    if not question.strip():
        st.warning("Please enter a question first.")

    elif not os.getenv("LLM_API_KEY"):
        st.error(
            "LLM_API_KEY is missing. "
            "Please configure it in Streamlit Cloud Secrets."
        )

    else:
        try:
            with st.spinner("Searching documents and generating answer..."):

                chunks = retrieve(store, question.strip())

                if not chunks:
                    response = (
                        "The knowledge base does not contain "
                        "sufficient information."
                    )
                else:
                    response = answer(question.strip(), chunks)

            st.divider()
            st.subheader("🤖 Assistant Response")
            st.markdown(response)

            # -----------------------------------
            # DISPLAY SOURCE DOCUMENTS
            # -----------------------------------

            if chunks:
                with st.expander("📚 View Retrieved Source Documents"):

                    for index, chunk in enumerate(chunks, start=1):

                        st.markdown(
                            f"**Source {index}: {chunk.get('source', 'Unknown')}**"
                        )

                        st.write(chunk.get("text", ""))

                        st.caption(
                            f"Retrieval distance: "
                            f"{chunk.get('distance', 'N/A')}"
                        )

                        st.divider()

        except Exception as error:
            st.error(f"Something went wrong: {error}")


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "RAG Maintenance Assistant | AI-powered technical knowledge support"
)
