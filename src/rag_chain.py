import os
import sys
import time
import streamlit as st

# Ensure project root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from src.vector_store import search_similar_chunks

# Load local environment if running locally
load_dotenv()

# Strict Prompt Template forcing clean plain text
PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise AI assistant answering questions about India's Health Transformation.

CRITICAL FORMATTING INSTRUCTIONS:
- Respond in clean, beautifully structured Markdown text.
- Do NOT output JSON, dictionary lists, or metadata.
- Answer strictly based on the provided PIB context below.

--- PROVIDED CONTEXT ---
{context}

--- USER QUESTION ---
{question}

--- GROUNDED ANSWER ---"""
)

# Ordered fastest/preferred first
CANDIDATE_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]


def get_active_api_key() -> str:
    """Dynamically retrieve clean API key from environment."""
    raw_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return raw_key.strip().strip('"').strip("'")


def format_context(retrieved_chunks: list[dict]) -> str:
    """Formats retrieved vector store chunks into string context."""
    context_str = ""
    for idx, chunk in enumerate(retrieved_chunks, 1):
        context_str += f"--- CONTEXT CHUNK {idx} (Title: {chunk['title']}) ---\n"
        context_str += f"{chunk['content']}\n\n"
    return context_str


def _extract_text(response) -> str:
    """Extracts pure string text from a LangChain LLM response."""
    if hasattr(response, "content"):
        res_content = response.content
        if isinstance(res_content, list):
            text_parts = [
                item.get("text", "")
                for item in res_content
                if isinstance(item, dict) and "text" in item
            ]
            return "\n".join(text_parts) if text_parts else str(res_content)
        return str(res_content)
    return str(response)


@st.cache_resource
def get_llm(api_key: str, model_name: str):
    """Caches the ChatGoogleGenerativeAI client so it isn't recreated on every query."""
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2,
        max_retries=1,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def generate_rag_answer(user_question: str, top_k: int = 3) -> dict:
    api_key = get_active_api_key()

    if not api_key:
        return {
            "question": user_question,
            "answer": "Error: GEMINI_API_KEY is missing or empty. Please set GEMINI_API_KEY in Streamlit Secrets.",
            "source_chunks": [],
            "model_used": None,
            "timings": None,
        }

    # 1. Retrieve relevant chunks from cached ChromaDB collection
    t0 = time.perf_counter()
    chunks = search_similar_chunks(user_question, top_k=top_k)
    t1 = time.perf_counter()

    formatted_context = format_context(chunks)

    # 2. Invoke cached LLM with minimal retries to avoid long fallback stalls
    clean_answer = None
    last_error = None
    used_model = None

    for model_name in CANDIDATE_MODELS:
        try:
            llm = get_llm(api_key, model_name)
            chain = PROMPT_TEMPLATE | llm
            response = chain.invoke({
                "context": formatted_context,
                "question": user_question
            })
            text = _extract_text(response)
            if text and len(text.strip()) > 0:
                clean_answer = text.strip()
                used_model = model_name
                break
        except Exception as e:
            last_error = str(e)
            continue

    t2 = time.perf_counter()

    if not clean_answer:
        clean_answer = f"Error generating answer: {last_error}"

    return {
        "question": user_question,
        "answer": clean_answer,
        "source_chunks": chunks,
        "model_used": used_model,
        "timings": {
            "retrieval_s": round(t1 - t0, 2),
            "llm_s": round(t2 - t1, 2),
            "total_s": round(t2 - t0, 2),
        },
    }
