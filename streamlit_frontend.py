import uuid
import re

import streamlit as st

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)

from streamlit_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Student Education Chatbot",
    page_icon="🎓",
    layout="wide",
)


# ============================================================
# UTILITIES
# ============================================================

def generate_thread_id():

    return str(
        uuid.uuid4()
    )


def add_thread(
    thread_id
):

    if (
        thread_id
        not in st.session_state[
            "chat_threads"
        ]
    ):

        st.session_state[
            "chat_threads"
        ].append(
            thread_id
        )


def reset_chat():

    thread_id = (
        generate_thread_id()
    )

    st.session_state[
        "thread_id"
    ] = thread_id

    add_thread(
        thread_id
    )

    st.session_state[
        "message_history"
    ] = []


def clean_stream_text(
    text: str
) -> str:
    """
    Remove model thinking tags
    from streamed content.
    """

    if not text:

        return ""

    # Remove complete think blocks
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove standalone tags
    text = re.sub(
        r"</?think>",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text.strip()


def load_conversation(
    thread_id
):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get(
        "messages",
        []
    )


# ============================================================
# SESSION INITIALIZATION
# ============================================================

if "message_history" not in st.session_state:

    st.session_state[
        "message_history"
    ] = []


if "thread_id" not in st.session_state:

    st.session_state[
        "thread_id"
    ] = generate_thread_id()


if "chat_threads" not in st.session_state:

    st.session_state[
        "chat_threads"
    ] = retrieve_all_threads()


if "ingested_docs" not in st.session_state:

    st.session_state[
        "ingested_docs"
    ] = {}


add_thread(
    st.session_state[
        "thread_id"
    ]
)


thread_key = str(
    st.session_state[
        "thread_id"
    ]
)


thread_docs = (
    st.session_state[
        "ingested_docs"
    ]
    .setdefault(
        thread_key,
        {}
    )
)


threads = (
    st.session_state[
        "chat_threads"
    ][::-1]
)


selected_thread = None


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "🎓 Student Education Chatbot"
)

st.sidebar.markdown(
    f"**Thread ID:** `{thread_key}`"
)


# ============================================================
# NEW CHAT
# ============================================================

if st.sidebar.button(
    "➕ New Chat",
    use_container_width=True,
):

    reset_chat()

    st.rerun()


# ============================================================
# CURRENT DOCUMENT
# ============================================================

if thread_docs:

    latest_doc = list(
        thread_docs.values()
    )[-1]

    st.sidebar.success(
        f"📄 Using `{latest_doc.get('filename')}`\n\n"
        f"Chunks: {latest_doc.get('chunks')}\n\n"
        f"Pages: {latest_doc.get('documents')}"
    )

else:

    st.sidebar.info(
        "📄 No PDF indexed for this chat."
    )


# ============================================================
# PDF UPLOAD
# ============================================================

uploaded_pdf = st.sidebar.file_uploader(
    "Upload study material",
    type=["pdf"],
)


if uploaded_pdf:

    if (
        uploaded_pdf.name
        in thread_docs
    ):

        st.sidebar.info(
            f"`{uploaded_pdf.name}` "
            "is already processed."
        )

    else:

        with st.sidebar.status(
            "📚 Indexing PDF...",
            expanded=True,
        ) as status_box:

            try:

                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                )

                thread_docs[
                    uploaded_pdf.name
                ] = summary

                status_box.update(
                    label="✅ PDF indexed successfully",
                    state="complete",
                    expanded=False,
                )

            except Exception as e:

                status_box.update(
                    label="❌ PDF indexing failed",
                    state="error",
                    expanded=True,
                )

                st.sidebar.error(
                    str(e)
                )


# ============================================================
# PAST CONVERSATIONS
# ============================================================

st.sidebar.subheader(
    "💬 Past conversations"
)


if not threads:

    st.sidebar.write(
        "No past conversations yet."
    )

else:

    for thread_id in threads:

        if st.sidebar.button(
            str(thread_id),
            key=f"side-thread-{thread_id}",
            use_container_width=True,
        ):

            selected_thread = (
                thread_id
            )


# ============================================================
# MAIN UI
# ============================================================

st.title(
    "🎓 Student Education Chatbot"
)

st.caption(
    "Ask questions about education, academics, "
    "learning, programming, science, mathematics, "
    "and other educational topics."
)


# ============================================================
# SHOW MESSAGE HISTORY
# ============================================================

for message in st.session_state[
    "message_history"
]:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# USER INPUT
# ============================================================

user_input = st.chat_input(
    "Ask your education question..."
)


if user_input:

    # --------------------------------------------------------
    # Save user message
    # --------------------------------------------------------

    st.session_state[
        "message_history"
    ].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    # --------------------------------------------------------
    # Display user message
    # --------------------------------------------------------

    with st.chat_message(
        "user"
    ):

        st.markdown(
            user_input
        )

    # --------------------------------------------------------
    # LangGraph configuration
    # --------------------------------------------------------

    CONFIG = {

        "configurable": {
            "thread_id": thread_key,
        },

        "metadata": {
            "thread_id": thread_key,
        },

        "run_name": "student_chat",
    }

    # --------------------------------------------------------
    # Assistant
    # --------------------------------------------------------

    with st.chat_message(
        "assistant"
    ):

        response_container = (
            st.empty()
        )

        full_response = ""

        try:

            # IMPORTANT:
            # Stream only one graph execution.

            for (
                message_chunk,
                metadata,
            ) in chatbot.stream(

                {
                    "messages": [
                        HumanMessage(
                            content=user_input
                        )
                    ]
                },

                config=CONFIG,

                stream_mode="messages",
            ):

                # --------------------------------------------
                # Only process AI messages
                # --------------------------------------------

                if not isinstance(
                    message_chunk,
                    AIMessage,
                ):

                    continue

                content = (
                    message_chunk.content
                )

                # --------------------------------------------
                # Ignore non-string content
                # --------------------------------------------

                if not isinstance(
                    content,
                    str,
                ):

                    continue

                # --------------------------------------------
                # Add chunk
                # --------------------------------------------

                full_response += content

                # --------------------------------------------
                # Clean thinking
                # --------------------------------------------

                display_response = (
                    clean_stream_text(
                        full_response
                    )
                )

                # --------------------------------------------
                # Display ONE answer
                # --------------------------------------------

                if display_response:

                    response_container.markdown(
                        display_response
                    )

            # ------------------------------------------------
            # Final cleanup
            # ------------------------------------------------

            full_response = (
                clean_stream_text(
                    full_response
                )
            )

            if not full_response:

                full_response = (
                    "I couldn't generate an answer. "
                    "Please try again."
                )

            response_container.markdown(
                full_response
            )

        except Exception as e:

            full_response = ""

            response_container.error(
                f"❌ Error: {str(e)}"
            )

    # --------------------------------------------------------
    # Save ONE assistant message
    # --------------------------------------------------------

    st.session_state[
        "message_history"
    ].append(
        {
            "role": "assistant",
            "content": full_response,
        }
    )

    # --------------------------------------------------------
    # Document metadata
    # --------------------------------------------------------

    doc_meta = (
        thread_document_metadata(
            thread_key
        )
    )

    if doc_meta:

        st.caption(
            f"📄 Document: "
            f"{doc_meta.get('filename')} "
            f"| Chunks: "
            f"{doc_meta.get('chunks')} "
            f"| Pages: "
            f"{doc_meta.get('documents')}"
        )


# ============================================================
# DIVIDER
# ============================================================

st.divider()


# ============================================================
# LOAD SELECTED CONVERSATION
# ============================================================

if selected_thread:

    st.session_state[
        "thread_id"
    ] = selected_thread

    messages = (
        load_conversation(
            selected_thread
        )
    )

    temp_messages = []

    for msg in messages:

        if isinstance(
            msg,
            HumanMessage,
        ):

            role = "user"

        elif isinstance(
            msg,
            AIMessage,
        ):

            role = "assistant"

        else:

            continue

        content = msg.content

        if not isinstance(
            content,
            str,
        ):

            continue

        content = (
            clean_stream_text(
                content
            )
        )

        if not content:

            continue

        temp_messages.append(
            {
                "role": role,
                "content": content,
            }
        )

    st.session_state[
        "message_history"
    ] = temp_messages

    st.session_state[
        "ingested_docs"
    ].setdefault(
        str(selected_thread),
        {},
    )

    st.rerun()