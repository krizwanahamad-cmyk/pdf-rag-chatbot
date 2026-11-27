
import streamlit as st
import requests
import time

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚")

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_BASE = "https://generativelanguage.googleapis.com/upload/v1beta"

MODEL = "gemini-3.8-flash"

st.title("📚 My PDF RAG Chatbot")
st.caption("Powered by Gemini File Search")

# Read API key from Streamlit Cloud secrets
try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    st.error("Please configure GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()


def create_store():

    url = f"{API_BASE}/fileSearchStores?key={API_KEY}"

    payload = {
        "displayName": "my-pdf-knowledge-base",
        "embeddingModel": "models/gemini-embedding-2"
    }

    response = requests.post(
        url, json=payload, timeout=60
    )
    response.raise_for_status()

    return response.json()["name"]


def upload_pdf_to_store(pdf, store_name):

    url = (
        f"{UPLOAD_BASE}/{store_name}:uploadToFileSearchStore"
        f"?key={API_KEY}"
    )

    file_bytes = pdf.getvalue()

    # Start resumable upload
    headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(file_bytes)),
        "X-Goog-Upload-Header-Content-Type": "application/pdf",
        "Content-Type": "application/json"
    }

    metadata = {
        "displayName": pdf.name,
        "chunkingConfig": {
            "whiteSpaceConfig": {
                "maxTokensPerChunk": 500,
                "maxOverlapTokens": 100
            }
        }
    }

    response = requests.post(
        url,
        headers=headers,
        json=metadata,
        timeout=60
    )
    response.raise_for_status()

    upload_url = response.headers.get("X-Goog-Upload-URL")

    if not upload_url:
        raise Exception("Upload URL was not returned.")

    # Upload PDF bytes
    upload_response = requests.post(
        upload_url,
        headers={
            "X-Goog-Upload-Command": "upload, finalize",
            "X-Goog-Upload-Offset": "0",
            "Content-Length": str(len(file_bytes))
        },
        data=file_bytes,
        timeout=180
    )
    upload_response.raise_for_status()

    return upload_response.json()


def wait_for_indexing(operation):

    operation_name = operation["name"]

    status_url = f"{API_BASE}/{operation_name}"

    while True:

        response = requests.get(
            status_url,
            params={"key": API_KEY},
            timeout=60
        )
        response.raise_for_status()

        result = response.json()

        if result.get("error"):
            raise Exception(str(result["error"]))

        if result.get("done"):
            return result

        time.sleep(3)


def ask_question(question, store_name):

    url = (
        f"{API_BASE}/models/{MODEL}:generateContent"
        f"?key={API_KEY}"
    )

    payload = {
        "systemInstruction": {
            "parts": [{
                "text": (
                    "You are a PDF document assistant. "
                    "Answer using only information retrieved "
                    "from the uploaded PDF. "
                    "If the answer is not available, "
                    "say that it is not present in the document. "
                    "Give detailed explanations where appropriate."
                )
            }]
        },

        "contents": [{
            "role": "user",
            "parts": [{"text": question}]
        }],

        "tools": [{
            "file_search": {
                "file_search_store_names": [store_name]
            }
        }]
    }

    response = requests.post(
        url,
        json=payload,
        timeout=120
    )
    response.raise_for_status()

    data = response.json()

    return data["candidates"][0]["content"]["parts"][0]["text"]


# Initialize session state
if "store_name" not in st.session_state:
    st.session_state.store_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# PDF upload
with st.sidebar:

    st.header("Your Documents")

    pdf = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"]
    )

    if st.button("Process PDF", disabled=pdf is None):

        try:
            with st.spinner("Creating knowledge base..."):

                store = create_store()

                operation = upload_pdf_to_store(
                    pdf, store
                )

                wait_for_indexing(operation)

                st.session_state.store_name = store
                st.session_state.messages = []

            st.success("PDF indexed successfully!")

        except Exception as e:
            st.error(f"PDF processing failed: {e}")


# Chat interface
if st.session_state.store_name:

    st.success("Document ready. Ask your questions.")

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask something about your PDF...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Searching PDF and generating answer..."):

                    answer = ask_question(
                        question,
                        st.session_state.store_name
                    )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Error: {e}")

else:
    st.info("Upload a PDF from the sidebar to begin.")
