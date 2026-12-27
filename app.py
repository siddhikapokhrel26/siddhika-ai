
import streamlit as st
import os
import json
from datetime import datetime
import uuid

from dotenv import load_dotenv

from rag import (
    load_documents,
    create_vectorstore,
    save_vectorstore,
    load_vectorstore,
    retrieve_documents,
    generate_answer
)

# --------------------------------------------------
# 1. BASIC CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="AI RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

HISTORY_FILE = "chat_history/chat.json"


# --------------------------------------------------
# 2. CHAT HISTORY FUNCTIONS
# --------------------------------------------------


def load_chat_history():

    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError):
            return {}

    return {}


def save_chat_history(chats):

    os.makedirs("chat_history", exist_ok=True)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(chats, file, indent=4, ensure_ascii=False)




# --------------------------------------------------
# 3. INITIALIZE SESSION STATE
# --------------------------------------------------

if "chats" not in st.session_state:
    st.session_state.chats = load_chat_history()

    # Convert old chat history format if necessary
    if isinstance(st.session_state.chats, list):
        old_messages = st.session_state.chats

        if old_messages:
            st.session_state.chats = {
                "previous_chat": {
                    "title": "Previous Chat",
                    "messages": old_messages
                }
            }
        else:
            st.session_state.chats = {}

# Create a new chat if no chats exist
if not st.session_state.chats:
    new_chat_id = str(uuid.uuid4())

    st.session_state.chats[new_chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.active_chat_id = new_chat_id
    save_chat_history(st.session_state.chats)

# Set active chat
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = next(iter(st.session_state.chats))

# Ensure active chat exists
if st.session_state.active_chat_id not in st.session_state.chats:
    st.session_state.active_chat_id = next(iter(st.session_state.chats))

if "messages" not in st.session_state:
    st.session_state.messages = st.session_state.chats[
        st.session_state.active_chat_id
    ]["messages"]

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_vectorstore()

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "suggested_question" not in st.session_state:
    st.session_state.suggested_question = None


# --------------------------------------------------
# 4. CUSTOM PAGE DESIGN
# --------------------------------------------------


st.markdown("""
<style>

/* Center profile photo on welcome screen */
.st-key-welcome_photo [data-testid="stImage"] {
    display: flex;
    justify-content: center;
    width: 100%;
}

/* Main application background */
.stApp {
    background-color: #FAF9FD;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #F0EDF8;
    border-right: 1px solid #E5DDF2;
}

/* Sidebar title */
section[data-testid="stSidebar"] h1 {
    color: #493477;
    font-size: 27px;
}

/* Main heading */
.main-title {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
    color: #493477;
    margin-top: 25px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #81778F;
    font-size: 16px;
    margin-bottom: 35px;
}

/* Chat messages */
.stChatMessage {
    border-radius: 16px;
    padding: 15px;
    border: 1px solid #EEE9F5;
}

/* Buttons */
.stButton button {
    background-color: #7051B5;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 9px 15px;
}

.stButton button:hover {
    background-color: #594092;
    color: white;
}

/* Chat input */
.stChatInput {
    border-radius: 16px;
}

/* Headings */
h1, h2, h3 {
    color: #493477;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.image("profile.jpg", width=130)

    st.title("Siddhika AI")
    st.caption("Your Personal AI Assistant")

    st.divider()

    # NEW CHAT
    if st.button("＋ New Chat", use_container_width=True):

        current_id = st.session_state.active_chat_id

        st.session_state.chats[current_id]["messages"] = (
            st.session_state.messages
        )

        new_chat_id = str(uuid.uuid4())

        st.session_state.chats[new_chat_id] = {
            "title": "New Chat",
            "messages": []
        }

        st.session_state.active_chat_id = new_chat_id
        st.session_state.messages = []

        save_chat_history(st.session_state.chats)
        st.rerun()

    # CHAT HISTORY
    st.subheader("💬 Chat History")

    for chat_id, chat in reversed(list(st.session_state.chats.items())):

        col1, col2 = st.columns([5, 1])

        with col1:
            if st.button(
                f"💬 {chat['title']}",
                key=f"chat_{chat_id}",
                use_container_width=True
            ):
                st.session_state.active_chat_id = chat_id
                st.session_state.messages = chat["messages"]
                st.rerun()

        with col2:
            if st.button(
                "✖",
                key=f"delete_{chat_id}",
                help="Delete this conversation",
                use_container_width=True
            ):
                del st.session_state.chats[chat_id]

                if st.session_state.active_chat_id == chat_id:
                    new_chat_id = str(uuid.uuid4())

                    st.session_state.chats[new_chat_id] = {
                        "title": "New Chat",
                        "messages": []
                    }

                    st.session_state.active_chat_id = new_chat_id
                    st.session_state.messages = []

                save_chat_history(st.session_state.chats)
                st.rerun()

    st.divider()

    if st.button(
        "🗑️ Clear Current Chat",
        key="clear_current_chat_button",
        use_container_width=True
    ):
        st.session_state.messages = []

        current_id = st.session_state.active_chat_id
        st.session_state.chats[current_id]["messages"] = []
        st.session_state.chats[current_id]["title"] = "New Chat"

        save_chat_history(st.session_state.chats)
        st.rerun()


    st.divider()

    # UPLOAD DOCUMENTS - LOWER SECTION
    st.subheader("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose your documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if uploaded_files:

            with st.spinner("Reading and processing documents..."):

                try:
                    documents = load_documents(uploaded_files)

                    if not documents:
                        st.error("No readable documents found.")

                    else:
                        vectorstore = create_vectorstore(
                            documents,
                            existing_vectorstore=st.session_state.vectorstore
                        )

                        save_vectorstore(vectorstore)
                        st.session_state.vectorstore = vectorstore

                        st.session_state.document_names = list(
                            dict.fromkeys(
                                doc.metadata.get("source", "Unknown")
                                for doc in documents
                            )
                        )

                        st.success(
                            f"Successfully processed {len(uploaded_files)} files!"
                        )

                except Exception as e:
                    st.error(f"Processing failed: {e}")

        else:
            st.warning("Please upload at least one document.")

    st.divider()

    # UPLOADED DOCUMENTS
    st.subheader("📚 Uploaded Documents")

    if st.session_state.document_names:

        for name in st.session_state.document_names:
            st.write(f"📄 {name}")

    elif st.session_state.vectorstore is not None:

        st.info("An existing vector database is loaded.")

    else:
        st.caption("No documents processed yet.")


# --------------------------------------------------
# 6. MAIN CHAT INTERFACE
# --------------------------------------------------

st.markdown(
    '<div class="main-title">✨ Welcome to Siddhika AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your personal AI assistant — get to know Siddhika, her education, experience, skills and projects.</div>',
    unsafe_allow_html=True
)




# Personal welcome screen

if not st.session_state.messages:

    st.markdown("<br>", unsafe_allow_html=True)

    left, center, right = st.columns([1, 2, 1])

    with center:
        st.markdown(
    '<div style="display:flex; justify-content:center;">'
    '<img src="data:image/jpeg;base64,'
    + __import__("base64").b64encode(open("profile.jpg", "rb").read()).decode()
    + '" width="160" style="border-radius:50%;">'
    '</div>',
    unsafe_allow_html=True
)

        st.markdown(
            '<div class="main-title">Hello, I am Siddhika AI!</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="subtitle">'
            'Your personal AI assistant. Ask me about Siddhika, '
            'her education, experience, skills and projects.'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown("### ✨ What would you like to know?")

col1, col2 = st.columns(2)

with col1:
    if st.button("👩 About Siddhika", use_container_width=True):
        st.session_state.suggested_question = "Who is Siddhika Pokhrel?"

    if st.button("🎓 Education", use_container_width=True):
        st.session_state.suggested_question = "What is Siddhika studying?"

with col2:
    if st.button("💼 Work Experience", use_container_width=True):
        st.session_state.suggested_question = "Where has Siddhika worked?"

    if st.button("💻 Technical Skills", use_container_width=True):
        st.session_state.suggested_question = "What are Siddhika's technical skills and projects?"


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 View Sources"):

                for source in message["sources"]:
                    st.write(
                        f"📄 {source['filename']} | Page: {source['page']}"
                    )


# --------------------------------------------------
# 7. USER QUESTION AND AI RESPONSE
# --------------------------------------------------

question = st.chat_input("Ask a question about your documents...")
if st.session_state.get("suggested_question"):
    question = st.session_state.suggested_question
    st.session_state.suggested_question = None

if question:

    # Display user question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Check vector database

    if st.session_state.vectorstore is None:

        answer = "Please upload and process your documents before asking questions."
        sources = []

    else:

        with st.chat_message("assistant"):

            with st.spinner("Searching your documents..."):

                try:
                    retrieved_docs = retrieve_documents(
                        question,
                        st.session_state.vectorstore
                    )

                    answer = generate_answer(
                        question,
                        retrieved_docs
                    )

                    sources = []

                    for doc in retrieved_docs:

                        filename = doc.metadata.get(
                            "source", "Unknown"
                        )

                        page = doc.metadata.get("page", "N/A")

                        if isinstance(page, int):
                            page = page + 1

                        source = {
                            "filename": filename,
                            "page": page
                        }

                        if source not in sources:
                            sources.append(source)

                except Exception as e:

                    answer = f"An error occurred: {e}"
                    sources = []

            st.markdown(answer)

            if sources:

                with st.expander("📚 View Sources"):

                    for source in sources:

                        st.write(
                            f"📄 {source['filename']} | "
                            f"Page: {source['page']}"
                        )

   
    # Save assistant response

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "timestamp": datetime.now().isoformat()
    })

    # Update the active conversation
    current_id = st.session_state.active_chat_id

    st.session_state.chats[current_id]["messages"] = (
        st.session_state.messages
    )

    # Generate a title from the first user message
    if st.session_state.chats[current_id]["title"] == "New Chat":

        st.session_state.chats[current_id]["title"] = question[:30]

    # Save all conversations
    save_chat_history(st.session_state.chats)

    st.rerun()
