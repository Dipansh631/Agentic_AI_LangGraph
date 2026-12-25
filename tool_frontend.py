import sqlite3
import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from tool_file_run_backend import chatbot, retrieve_all_threads

DB_PATH = "chatbot.db"


# **************************************** Database Thread Titles ********************

def init_thread_titles_db(db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS thread_titles (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def get_all_thread_titles(db_path: str = DB_PATH) -> dict[str, str]:
    init_thread_titles_db(db_path)
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        rows = conn.execute("SELECT thread_id, title FROM thread_titles").fetchall()
    return {str(thread_id): title for thread_id, title in rows}


def upsert_thread_title(thread_id: str, title: str, db_path: str = DB_PATH) -> None:
    init_thread_titles_db(db_path)
    clean_title = " ".join(title.strip().split()) or "New Chat"
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.execute(
            """
            INSERT INTO thread_titles (thread_id, title, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(thread_id) DO UPDATE SET
                title = excluded.title,
                updated_at = CURRENT_TIMESTAMP
            """,
            (str(thread_id), clean_title),
        )
        conn.commit()


# **************************************** Utility Functions *************************

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def make_thread_title(text: str, max_len: int = 30) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return "New Chat"
    if len(clean) <= max_len:
        return clean
    return clean[:max_len].rstrip() + "..."


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content) if content is not None else ""


def add_thread(thread_id: str, title: str = "New Chat") -> None:
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)
    if tid not in st.session_state["thread_titles"]:
        st.session_state["thread_titles"][tid] = title
        upsert_thread_title(tid, title)


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id, "New Chat")
    st.session_state["message_history"] = []


def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    return state.values.get("messages", [])


# **************************************** Session Setup ******************************

init_thread_titles_db()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = get_all_thread_titles()

if "chat_threads" not in st.session_state:
    db_threads = [str(t) for t in retrieve_all_threads()]
    titled_threads = list(st.session_state["thread_titles"].keys())
    merged = []
    for tid in db_threads + titled_threads:
        if tid not in merged:
            merged.append(tid)
    st.session_state["chat_threads"] = merged

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

add_thread(st.session_state["thread_id"], "New Chat")


# **************************************** Sidebar UI *********************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

active_thread = st.session_state["thread_id"]
current_title = st.session_state["thread_titles"].get(active_thread, "New Chat")
with st.sidebar.expander("Rename Active Chat", expanded=False):
    renamed = st.text_input("Thread name", value=current_title, key="rename_thread_input")
    if st.button("Save Name", use_container_width=True):
        clean_name = make_thread_title(renamed, max_len=60)
        st.session_state["thread_titles"][active_thread] = clean_name
        upsert_thread_title(active_thread, clean_name)
        st.rerun()

st.sidebar.header("My Conversations")

for thread_id in reversed(st.session_state["chat_threads"]):
    tid = str(thread_id)
    title = st.session_state["thread_titles"].get(tid, "New Chat")
    button_label = f"● {title}" if tid == active_thread else title
    if st.sidebar.button(button_label, key=f"thread_{tid}", use_container_width=True):
        st.session_state["thread_id"] = tid
        messages = load_conversation(tid)
        message_history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            elif isinstance(msg, AIMessage) and not msg.tool_calls:
                role = "assistant"
            else:
                continue
            message_history.append(
                {"role": role, "content": _content_to_text(msg.content)}
            )
        st.session_state["message_history"] = message_history
        st.rerun()


# **************************************** Main UI ************************************

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    thread_id = st.session_state["thread_id"]
    title_updated = False
    if st.session_state["thread_titles"].get(thread_id, "New Chat") == "New Chat":
        auto_title = make_thread_title(user_input)
        st.session_state["thread_titles"][thread_id] = auto_title
        upsert_thread_title(thread_id, auto_title)
        title_updated = True

    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "chat_turn",
    }

    def stream_tokens():
        for message_chunk, metadata in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") != "chat_node":
                continue
            text = _content_to_text(getattr(message_chunk, "content", ""))
            if text:
                yield text

    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_tokens())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": _content_to_text(ai_message)}
    )

    if title_updated:
        st.rerun()