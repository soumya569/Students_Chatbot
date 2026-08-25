from __future__ import annotations

import os
import re
import sqlite3
import tempfile

from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
)

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is not set in the .env file"
    )


# ============================================================
# GROQ LLM
# ============================================================

llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=GROQ_API_KEY,
    temperature=0,
)


# ============================================================
# OLLAMA EMBEDDINGS
# ============================================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# ============================================================
# THREAD STORAGE
# ============================================================

_THREAD_RETRIEVERS: Dict[str, Any] = {}

_THREAD_METADATA: Dict[str, dict] = {}


# ============================================================
# RESPONSE CLEANER
# ============================================================

def clean_ai_response(text: str) -> str:
    """
    Remove model thinking/reasoning sections.

    Example:

    <think>
    internal reasoning...
    </think>

    Final answer

    becomes:

    Final answer
    """

    if not text:
        return ""

    # Remove complete thinking blocks
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove remaining tags
    text = re.sub(
        r"</?think>",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text.strip()


# ============================================================
# GREETING RESPONSES
# ============================================================

GREETING_RESPONSES = {

    "hi":
        "👋 Hello! How can I help you with your studies today?",

    "hii":
        "👋 Hello! How can I help you with your studies today?",

    "hiii":
        "👋 Hello! How can I help you with your studies today?",

    "hello":
        "👋 Hello! How can I help you with your studies today?",

    "helloo":
        "👋 Hello! How can I help you with your studies today?",

    "hey":
        "👋 Hey! What would you like to study today?",

    "good morning":
        "🌞 Good morning! How can I help you with your studies?",

    "good afternoon":
        "🌤️ Good afternoon! What would you like to learn?",

    "good evening":
        "🌆 Good evening! What would you like to study?",

    "good night":
        "🌙 Good night! Have a great day of learning tomorrow!",

    "how are you":
        "😊 I'm doing well! What would you like to study today?",

    "how r you":
        "😊 I'm doing well! What would you like to study today?",

    "how are u":
        "😊 I'm doing well! What would you like to study today?",

    "who are you":
        "I am a student education assistant. I can help you learn and understand academic topics.",
}


def get_greeting_response(
    question: str
) -> Optional[str]:

    question = question.lower().strip()

    # Remove common punctuation
    question = (
        question
        .replace("!", "")
        .replace("?", "")
        .replace(".", "")
        .replace(",", "")
        .strip()
    )

    return GREETING_RESPONSES.get(
        question
    )


# ============================================================
# RETRIEVER
# ============================================================

def _get_retriever(
    thread_id: Optional[str]
):

    if (
        thread_id
        and thread_id in _THREAD_RETRIEVERS
    ):
        return _THREAD_RETRIEVERS[
            thread_id
        ]

    return None


# ============================================================
# PDF INGESTION
# ============================================================

def ingest_pdf(
    file_bytes: bytes,
    thread_id: str,
    filename: Optional[str] = None,
) -> dict:

    if not file_bytes:

        raise ValueError(
            "No PDF data received."
        )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf",
    ) as temp_file:

        temp_file.write(
            file_bytes
        )

        temp_path = temp_file.name

    try:

        # ----------------------------------------------------
        # Load PDF
        # ----------------------------------------------------

        loader = PyPDFLoader(
            temp_path
        )

        docs = loader.load()

        if not docs:

            raise ValueError(
                "Could not extract any text from the PDF."
            )

        # ----------------------------------------------------
        # Split
        # ----------------------------------------------------

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=[
                "\n\n",
                "\n",
                " ",
                "",
            ],
        )

        chunks = splitter.split_documents(
            docs
        )

        if not chunks:

            raise ValueError(
                "No text chunks were created from the PDF."
            )

        # ----------------------------------------------------
        # FAISS
        # ----------------------------------------------------

        vector_store = FAISS.from_documents(
            chunks,
            embeddings,
        )

        # ----------------------------------------------------
        # Retriever
        # ----------------------------------------------------

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 4
            },
        )

        thread_id = str(
            thread_id
        )

        _THREAD_RETRIEVERS[
            thread_id
        ] = retriever

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        metadata = {
            "filename":
                filename
                or os.path.basename(
                    temp_path
                ),

            "documents":
                len(docs),

            "chunks":
                len(chunks),
        }

        _THREAD_METADATA[
            thread_id
        ] = metadata

        return metadata

    finally:

        try:

            os.remove(
                temp_path
            )

        except OSError:

            pass


# ============================================================
# LANGGRAPH STATE
# ============================================================

class ChatState(TypedDict):

    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ]


# ============================================================
# CHAT NODE
# ============================================================

def chat_node(
    state: ChatState,
    config=None,
):

    # --------------------------------------------------------
    # Get thread ID
    # --------------------------------------------------------

    thread_id = None

    if config:

        thread_id = (
            config
            .get(
                "configurable",
                {}
            )
            .get(
                "thread_id"
            )
        )

    thread_id = (
        str(thread_id)
        if thread_id
        else None
    )

    # --------------------------------------------------------
    # Latest user question
    # --------------------------------------------------------

    user_message = (
        state["messages"][-1].content
    )

    if not isinstance(
        user_message,
        str,
    ):

        user_message = str(
            user_message
        )

    user_message = user_message.strip()

    # ========================================================
    # GREETING
    # ========================================================

    greeting_response = (
        get_greeting_response(
            user_message
        )
    )

    if greeting_response:

        return {
            "messages": [
                AIMessage(
                    content=greeting_response
                )
            ]
        }

    # ========================================================
    # RETRIEVE PDF
    # ========================================================

    retriever = _get_retriever(
        thread_id
    )

    context_text = ""

    if retriever:

        try:

            docs = retriever.invoke(
                user_message
            )

            context_parts = []

            for doc in docs:

                if doc.page_content:

                    context_parts.append(
                        doc.page_content
                    )

            context_text = (
                "\n\n".join(
                    context_parts
                )
            )

        except Exception as e:

            print(
                "Retriever error:",
                e
            )

    # ========================================================
    # SYSTEM PROMPT
    # ========================================================

    system_prompt = f"""
You are a helpful Student Education Assistant.

Your purpose is to help students with EDUCATION,
LEARNING, ACADEMICS, STUDY, and KNOWLEDGE.

The education domain is broad.

You can answer questions about:

- School subjects
- College subjects
- University subjects
- Mathematics
- Physics
- Chemistry
- Biology
- Science
- Computer Science
- Programming
- Java
- Python
- C/C++
- JavaScript
- Artificial Intelligence
- Machine Learning
- Data Science
- Engineering
- Electronics
- Electrical engineering
- Mechanical engineering
- Civil engineering
- Medicine as an educational subject
- Nursing
- Pharmacy
- History
- Geography
- Economics
- Business
- Commerce
- Accounting
- Finance as an educational subject
- English
- Grammar
- Literature
- Languages
- Psychology
- Sociology
- Philosophy
- Research
- Assignments
- Homework
- Projects
- Exam preparation
- Competitive exams
- Entrance exams
- Career education
- Study techniques
- Programming problems
- Mathematical problems
- Scientific explanations
- Definitions
- Concepts
- Tutorials
- Academic writing

Basically, if the student is asking because they want
to LEARN, UNDERSTAND, SOLVE, or STUDY something,
it is an education-related question.

IMPORTANT RESPONSE RULES:

1. Give ONLY the final answer to the student.

2. NEVER show your internal reasoning.

3. NEVER output:
   <think>
   </think>

4. NEVER describe your thinking process.

5. NEVER output phrases such as:
   "Let's analyze the question"
   "My reasoning is"
   "Thinking process"
   "Mental refinement"
   "Self-correction"

6. Start directly with the answer.

7. Explain difficult concepts in simple student-friendly
   language.

8. Use headings, bullet points, examples, and code blocks
   when useful.

9. If the question is educational but there is no PDF,
   answer using your general knowledge.

10. If PDF context is provided, use it when relevant.

11. Do not invent information from the PDF.

12. If the question is clearly unrelated to education,
    politely say:

    "I can help with education, learning, academic,
    and study-related topics. Please ask me an
    education-related question."

PDF CONTEXT:

{context_text}
"""

    # ========================================================
    # MESSAGE HISTORY
    # ========================================================

    messages = [
        SystemMessage(
            content=system_prompt
        ),
        *state["messages"],
    ]

    # ========================================================
    # STREAM GROQ
    # ========================================================

    collected_content = []

    try:

        for chunk in llm.stream(
            messages
        ):

            content = chunk.content

            # Sometimes content can be non-string
            if isinstance(
                content,
                str,
            ):

                collected_content.append(
                    content
                )

    except Exception as e:

        raise RuntimeError(
            f"Groq error: {e}"
        )

    # ========================================================
    # FINAL RESPONSE
    # ========================================================

    full_response = "".join(
        collected_content
    )

    full_response = clean_ai_response(
        full_response
    )

    if not full_response:

        full_response = (
            "I couldn't generate an answer. "
            "Please try asking your question again."
        )

    return {
        "messages": [
            AIMessage(
                content=full_response
            )
        ]
    }


# ============================================================
# SQLITE CHECKPOINT
# ============================================================

conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False,
)

checkpointer = SqliteSaver(
    conn=conn
)


# ============================================================
# LANGGRAPH
# ============================================================

graph = StateGraph(
    ChatState
)

graph.add_node(
    "chat_node",
    chat_node
)

graph.add_edge(
    START,
    "chat_node"
)

chatbot = graph.compile(
    checkpointer=checkpointer
)


# ============================================================
# THREAD HELPERS
# ============================================================

def retrieve_all_threads():

    all_threads = set()

    try:

        for checkpoint in checkpointer.list(
            None
        ):

            try:

                thread_id = (
                    checkpoint.config[
                        "configurable"
                    ][
                        "thread_id"
                    ]
                )

                all_threads.add(
                    thread_id
                )

            except Exception:

                continue

    except Exception as e:

        print(
            "Thread retrieval error:",
            e
        )

    return list(
        all_threads
    )


# ============================================================
# DOCUMENT HELPERS
# ============================================================

def thread_has_document(
    thread_id: str
) -> bool:

    return (
        str(thread_id)
        in _THREAD_RETRIEVERS
    )


def thread_document_metadata(
    thread_id: str
) -> dict:

    return _THREAD_METADATA.get(
        str(thread_id),
        {},
    )