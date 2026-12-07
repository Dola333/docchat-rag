import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------- Settings ----------
EMBED_MODEL = "intfloat/multilingual-e5-small"  # supports English and Bangla
TOP_K = 5
CHUNK_WORDS = 180
CHUNK_STEP = 150
CACHE_DIR = Path(os.environ.get("CACHE_DIR", "cache"))
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the document excerpts provided. "
    "Each excerpt is labeled like [file.pdf p.3]. "
    "Cite the label after every fact you use, for example [file.pdf p.3]. "
    "If the answer is not in the excerpts, say clearly that you could not find it in the documents "
    "and do not guess. Keep answers short and clear. "
    "Always reply in the same language as the user's question: English for English, Bangla for Bangla. "
    "Never use Chinese unless the question is in Chinese."
)

EXAMPLES = [
    "Summarize this document in 5 bullet points",
    "What are the key points?",
    "এই ডকুমেন্টের সারাংশ বলো",
]

st.set_page_config(page_title="DocChat", layout="centered", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2.2rem; max-width: 820px;}
    h1 {letter-spacing: -0.02em; font-weight: 700;}
    .badge {display: inline-block; border: 1px solid #fff; border-radius: 999px;
            padding: 2px 10px; margin: 2px 6px 2px 0; font-size: 0.78rem;}
    .hint {color: #9a9a9a; font-size: 0.9rem;}
    div.stButton > button {border: 1px solid #fff; border-radius: 10px; background: #000; color: #fff;}
    div.stButton > button:hover {background: #fff; color: #000;}
    [data-testid="stChatInput"] {border-radius: 14px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Core functions ----------
@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)


def chunk_pdf(name, data):
    reader = PdfReader(io.BytesIO(data))
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        words = (page.extract_text() or "").split()
        for start in range(0, max(len(words), 1), CHUNK_STEP):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if len(piece) > 40:
                chunks.append({"source": name, "page": page_no, "text": piece})
    return chunks


def build_index(files, progress):
    """files: list of (name, bytes). Returns (chunks, embeddings). Cached on disk."""
    h = hashlib.sha256(EMBED_MODEL.encode())
    for name, data in files:
        h.update(name.encode())
        h.update(data)
    key = h.hexdigest()[:24]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path, emb_path = CACHE_DIR / f"{key}.json", CACHE_DIR / f"{key}.npy"

    if meta_path.exists() and emb_path.exists():
        progress.progress(1.0, text="Loaded saved index")
        return json.loads(meta_path.read_text(encoding="utf-8")), np.load(emb_path)

    chunks = []
    for name, data in files:
        chunks += chunk_pdf(name, data)
    if not chunks:
        return [], np.zeros((0, 1))

    embedder = get_embedder()
    texts = ["passage: " + c["text"] for c in chunks]
    parts = []
    for i in range(0, len(texts), 16):
        parts.append(embedder.encode(texts[i:i + 16], normalize_embeddings=True))
        progress.progress(min((i + 16) / len(texts), 1.0), text=f"Reading documents... {min(i + 16, len(texts))}/{len(texts)}")
    emb = np.vstack(parts)

    meta_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(emb_path, emb)
    return chunks, emb


def retrieve(question, chunks, emb):
    q = get_embedder().encode(["query: " + question], normalize_embeddings=True)[0]
    scores = emb @ q
    top = np.argsort(-scores)[:TOP_K]
    return [chunks[i] for i in top]


def stream_answer(api_key, question, hits, history):
    context = "\n\n".join(f"[{h['source']} p.{h['page']}]\n{h['text']}" for h in hits)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"})

    client = OpenAI(api_key=api_key, base_url=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL)
    stream = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL") or DEFAULT_MODEL,
        max_tokens=1000,
        messages=messages,
        stream=True,
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def show_sources(hits):
    seen = []
    for h in hits:
        label = f"{h['source']} p.{h['page']}"
        if label not in seen:
            seen.append(label)
    st.markdown("".join(f'<span class="badge">{s}</span>' for s in seen), unsafe_allow_html=True)
    with st.expander("View source text"):
        for h in hits:
            st.markdown(f"**{h['source']} p.{h['page']}**")
            st.caption(h["text"])


def chat_as_text(messages):
    lines = []
    for m in messages:
        who = "You" if m["role"] == "user" else "DocChat"
        lines.append(f"{who}: {m['content']}\n")
    return "\n".join(lines)


# ---------- State ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### DocChat")
    st.caption("Ask questions about your PDFs in English or Bangla.")
    uploaded = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("LLM_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        api_key = st.text_input("API key", type="password")

    status = st.empty()
    if st.session_state.messages:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.download_button(
            "Download chat",
            chat_as_text(st.session_state.messages),
            file_name="chat.txt",
            use_container_width=True,
        )

# ---------- Main ----------
st.title("DocChat")
st.markdown('<p class="hint">Answers come only from your documents, with page citations.</p>', unsafe_allow_html=True)

if not uploaded:
    st.info("Upload one or more PDF files in the sidebar to begin.")
    st.stop()

files = [(f.name, f.getvalue()) for f in uploaded]
bar = st.sidebar.progress(0.0, text="Preparing...")
chunks, emb = build_index(files, bar)
bar.empty()

if not chunks:
    st.error("No readable text found. Scanned PDFs (images) need OCR, which this app does not do.")
    st.stop()

status.success(f"{len(files)} file(s), {len(chunks)} passages ready")

if not st.session_state.messages:
    st.markdown("**Try a question**")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("hits"):
            show_sources(m["hits"])

question = st.chat_input("Ask a question about your documents") or st.session_state.pending
st.session_state.pending = None

if question:
    with st.chat_message("user"):
        st.markdown(question)
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        if not api_key:
            st.error("Add your API key in the sidebar, or set LLM_API_KEY.")
            st.stop()
        hits = retrieve(question, chunks, emb)
        try:
            with st.spinner("Searching your documents..."):
                gen = stream_answer(api_key, question, hits, history)
            answer = st.write_stream(gen)
            show_sources(hits)
            st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
        except Exception as e:
            st.error(f"The AI service returned an error: {e}")
