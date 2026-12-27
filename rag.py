
import os
import tempfile

from dotenv import load_dotenv

from openai import OpenAI

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# Load environment variables
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Check OpenRouter API key
if not OPENROUTER_API_KEY:
    raise ValueError("OpenRouter API key is missing. Check your .env file.")


# Initialize free local embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Initialize OpenRouter client
llm_client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)


# Document text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def load_documents(uploaded_files):
    """Read uploaded PDF, TXT and Markdown files."""

    documents = []

    for uploaded_file in uploaded_files:

        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        if suffix not in [".pdf", ".txt", ".md"]:
            continue

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(temp_path)
            else:
                loader = TextLoader(
                    temp_path,
                    encoding="utf-8",
                    autodetect_encoding=True
                )

            loaded_docs = loader.load()

            # Add original filename to metadata
            for doc in loaded_docs:
                doc.metadata["source"] = uploaded_file.name

                if suffix != ".pdf":
                    doc.metadata["page"] = "N/A"

            documents.extend(loaded_docs)

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return documents


def create_vectorstore(documents, existing_vectorstore=None):
    """Create or update the FAISS vector database."""

    if not documents:
        raise ValueError("No readable documents were uploaded.")

    chunks = text_splitter.split_documents(documents)

    if existing_vectorstore is not None:
        existing_vectorstore.add_documents(chunks)
        vectorstore = existing_vectorstore
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore


def save_vectorstore(vectorstore):
    """Save FAISS database locally."""

    os.makedirs("vectorstore", exist_ok=True)

    vectorstore.save_local(
        "vectorstore/faiss_index"
    )


def load_vectorstore():
    """Load an existing FAISS database."""

    if not os.path.exists("vectorstore/faiss_index/index.faiss"):
        return None

    return FAISS.load_local(
        "vectorstore/faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )


def retrieve_documents(question, vectorstore, k=4):
    """Retrieve relevant document chunks."""

    if vectorstore is None:
        return []

    results = vectorstore.similarity_search(
        question,
        k=k
    )

    return results


def generate_answer(question, retrieved_docs):
    """Generate an answer using OpenRouter."""

    if not retrieved_docs:
        return "I could not find relevant information in the uploaded documents."

    context = ""

    for doc in retrieved_docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")

        context += (
            f"\nSource: {source}, Page: {page}\n"
            f"Content: {doc.page_content}\n"
        )

    prompt = f"""
You are a helpful document-based AI assistant.

Answer the user's question using the provided document context.

Rules:
1. Use the document context to answer.
2. Do not invent information.
3. If the answer is not in the documents, say so.
4. Keep the answer clear and easy to understand.

Document Context:
{context}

User Question:
{question}
"""

    response = llm_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=1000
    )

    return response.choices[0].message.content
