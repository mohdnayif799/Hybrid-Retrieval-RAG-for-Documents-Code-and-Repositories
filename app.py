import html
import os
import tempfile
import time
import uuid

import streamlit as st
from dotenv import load_dotenv
from google import genai as google_genai
from langchain_core.messages import HumanMessage, AIMessage

from src.data_ingestion import load_documents, chunk_documents, SUPPORTED_EXTENSIONS
from src.vector_store import (
    create_chat_vector_store,
    append_to_vector_store,
    get_store_stats,
    store_exists,
)
from src.answer_display import without_images
from src.rag_chain import build_rag_chain
from src.example_repo import EXAMPLE_REPO, EXAMPLE_REPO_URL, load_example_repository
from src.query_log import CallCounter, is_quota_error, log_query, redact
from src.reranker import start_background_warmup
from src.response_cache import (
    batch_digest,
    cache_key,
    document_set_hash,
    is_cacheable,
)
from src.citations import (
    WHOLE_DOCUMENT_LABEL,
    build_inline_citations,
    doc_type_label,
    format_location,
    format_reference,
    is_whole_document,
    retrieval_badge,
)
from src.repo_ingestion import (
    RepositoryError,
    load_repository,
    parse_repo_url,
)
from demo_key import (
    SHARED_QUERY_LIMIT,
    get_api_key,
    increment_query_count,
    limit_reached,
    queries_remaining,
    shared_key_configured,
)

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hybrid-Retrieval RAG",
    layout="wide",
)

# ── Model warm-up ─────────────────────────────────────────────────────────────
# The service scales to zero, so a visitor's first page load often lands on a
# fresh container. Loading the embedding model and the reranker in a
# background thread now means the first question does not pay for it, and the
# page itself renders without waiting. Once per process; a no-op on reruns.
start_background_warmup()

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Active chat item */
.active-chat-item {
    background: linear-gradient(90deg, rgba(79,70,229,0.13) 0%, rgba(79,70,229,0.04) 100%);
    border-left: 3px solid #4F46E5;
    border-radius: 0 8px 8px 0;
    padding: 9px 14px;
    font-weight: 600;
    color: #4F46E5;
    margin: 2px 0 2px 0;
    font-size: 14px;
    line-height: 1.4;
    cursor: default;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
/* Inactive chat buttons */
div[data-testid="stSidebar"] div.stButton button {
    border-radius: 8px;
    font-size: 14px;
    text-align: left;
}
/* Status box */
.status-box {
    background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    line-height: 1.7;
}
.status-box-warn {
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.3);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    line-height: 1.7;
}
/* ── User message bubble ──────────────────────────────────────────────────
   Right-aligned, no avatar. The row is a flex container and the bubble is a
   flex item, so the bubble is sized by its CONTENT and only grows to the cap —
   a three-word question stays three words wide instead of becoming a
   full-width block.

   max-width uses min() of a percentage and an absolute cap so it is
   responsive in both directions: the rem cap stops the bubble sprawling on a
   wide monitor, the percentage keeps it proportional on a small one. At
   layout="wide" the 36rem cap normally wins, leaving roughly the left 60% of
   the reading column empty. No fixed pixel offsets anywhere. */
.user-msg-row {
    display: flex;
    justify-content: flex-end;
    margin: 1.75rem 0 0.55rem 0;
}
.user-msg {
    max-width: min(56%, 36rem);
    background: rgba(59, 130, 246, 0.10);
    border: 1px solid rgba(59, 130, 246, 0.20);
    border-radius: 1.15rem 1.15rem 0.35rem 1.15rem;
    padding: 0.7rem 1.05rem;
    font-size: 0.95rem;
    line-height: 1.55;
    text-align: left;
    white-space: pre-wrap;      /* keep newlines in multi-line questions */
    overflow-wrap: anywhere;    /* never let a long URL widen the bubble */
}
@media (max-width: 640px) {
    .user-msg { max-width: 86%; }
}
/* Example chips: pill-shaped, same as AgentCrew's example questions. */
.st-key-example_chips button {
    border-radius: 999px;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ── Demo-mode wording ─────────────────────────────────────────────────────────
# Word-for-word consistent with AgentCrew, which uses the same shared-key
# pattern, so both public demos read the same way ("runs" there, "queries"
# here, because that is what the limit counts in each app).
DEMO_LIMIT_MESSAGE = (
    f"You've used the {SHARED_QUERY_LIMIT} free demo queries. Add your own Gemini "
    "key (free at aistudio.google.com/apikey) under 'Use your own API key' to "
    "keep going."
)
NO_KEY_MESSAGE = (
    "This deployment has no shared demo key. Add your own Gemini key (free at "
    "aistudio.google.com/apikey) under 'Use your own API key'."
)
SHARED_QUOTA_MESSAGE = (
    "The shared demo quota is used up for now. Try again later or add your own key."
)
OWN_QUOTA_MESSAGE = (
    "Your API key hit its provider's quota or rate limit. Wait a moment and try "
    "again, or check the limits on your key."
)
DEMO_UNAVAILABLE_MESSAGE = (
    "The demo is temporarily unavailable. Try again later, or add your own key "
    "under 'Use your own API key'."
)
STORE_CLEARED_MESSAGE = (
    "This chat's indexed documents were cleared after a period of inactivity, "
    "to free memory on this shared demo. Add them again to keep asking about them."
)

# ── Model ─────────────────────────────────────────────────────────────────────
# Flash-Lite by default: one query makes 2-3 Gemini calls (rewrite, answer,
# and a title on the first message), and Flash-Lite's free daily quota is far
# larger than Flash's. RAG_MODEL picks the default, e.g. from the Dockerfile.
MODEL_CHOICES = ("gemini-3.5-flash-lite", "gemini-3.5-flash")
DEFAULT_MODEL = os.environ.get("RAG_MODEL", "").strip() or MODEL_CHOICES[0]
MODEL_OPTIONS = [DEFAULT_MODEL, *(m for m in MODEL_CHOICES if m != DEFAULT_MODEL)]

# ── "Try an example" ─────────────────────────────────────────────────────────
# Lets a visitor with nothing to upload see the app work in one click. The
# repository is a tag tarball shipped with the app (src/example_repo.py), so
# the example never calls GitHub and its content, and therefore the suggested
# question, can never drift.
EXAMPLE_REPO_SLUG = EXAMPLE_REPO.slug
EXAMPLE_REPO_HELP = (
    "itsdangerous 2.2.0: a small, BSD-licensed Python library for signing data "
    "(from the Flask team). 48 files; indexing takes under a minute."
)
EXAMPLE_QUESTION = (
    "How does itsdangerous reject a signed token that is older than max_age?"
)

# st.session_state key a suggestion chip writes its question to.
PENDING_QUESTION = "pending_question"


# ── Citation display ─────────────────────────────────────────────────────────
# Formatting lives in src/citations.py so it can be unit tested — importing
# app.py would execute this whole Streamlit script.


# ── Helper: LLM-generated chat title ─────────────────────────────────────────

def _generate_title(question: str, api_key: str, model: str) -> str:
    """
    Use Gemini to generate a concise 3-5 word title from the first question.
    Falls back to truncated question if the API call fails.
    """
    try:
        client = google_genai.Client(api_key=api_key)
        prompt = (
            "Generate a concise chat title (3 to 5 words maximum) that captures "
            "the topic of this question. Return ONLY the title — no punctuation, "
            "no quotes, no explanation.\n\n"
            f"Question: {question}"
        )
        resp  = client.models.generate_content(model=model, contents=prompt)
        title = resp.text.strip().strip('"\'').strip()
        words = title.split()
        if len(words) > 6:
            title = " ".join(words[:5]) + "..."
        return title if title else _auto_title(question)
    except Exception:
        return _auto_title(question)


# ── State helpers ─────────────────────────────────────────────────────────────

def _blank_chat() -> dict:
    return {
        "title":          "New Chat",
        "messages":       [],
        "lc_history":     [],
        "chroma_dir":     None,
        "uploaded_files": [],
        "repos":          [],
        "response_cache": {},
        # One digest per indexed batch (documents or a repository). Part of
        # the response-cache key, so adding documents invalidates cached
        # answers. See src/response_cache.py.
        "doc_digests":    [],
        # Message count when the example repo was indexed; the suggested
        # question is offered until the next message is sent.
        "example_hint_at": None,
    }


def _init():
    if "chats" not in st.session_state:
        first_id = str(uuid.uuid4())
        st.session_state.chats      = {first_id: _blank_chat()}
        st.session_state.chat_order = [first_id]
        st.session_state.active_id  = first_id


def _active() -> dict:
    return st.session_state.chats[st.session_state.active_id]


def _auto_title(text: str) -> str:
    text = text.strip()
    return (text[:30] + "...") if len(text) > 30 else text


def _render_user_message(text: str) -> None:
    """
    Draw a user turn as a right-aligned bubble with no avatar.

    Text is HTML-escaped rather than passed through st.markdown. Beyond the
    obvious injection reason, it means a question containing __init__.py or
    *asterisks* is shown exactly as typed instead of being reinterpreted as
    formatting — the same class of problem that mangled repository citations.
    """
    st.markdown(
        f'<div class="user-msg-row"><div class="user-msg">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


EARLIER_SOURCES_LABEL = "Sources"
SOURCE_CHUNKS_LABEL = "\U0001f4da Source Chunks Used"


def _render_source_chunks(source_docs) -> None:
    """One entry per retrieved chunk: reference, type, location, preview."""
    for i, doc in enumerate(source_docs, 1):
        sf    = doc.metadata.get("source", "unknown")
        stype = doc.metadata.get("source_type")
        whole = is_whole_document(doc)
        location = format_location(doc, i)
        if whole and os.path.splitext(sf)[1].lower() not in {".pdf", ".pptx"}:
            location = WHOLE_DOCUMENT_LABEL
        st.markdown(without_images(
            f"**{'Document' if whole else 'Chunk'} {i}** — `{format_reference(doc, i)}` "
            f"· {doc_type_label(sf, stype)} · **{location}**"
            f"{retrieval_badge(doc)}"
        ))
        st.caption(without_images(doc.page_content[:500] + "…"))
        st.divider()


def _render_sources(source_docs, collapsed: bool = False) -> None:
    """
    Draw the sources of one answer, directly under that answer.

    Single renderer shared by the history replay loop and the live response,
    so every answer keeps its own sources for the life of the chat.

    collapsed=False (the latest answer): the "Sources:" citation list, with
    the retrieved chunks in an expander below it.
    collapsed=True (every earlier answer): the same citations and chunks in
    one closed "Sources" expander, so a long chat shows only the latest
    answer's sources in full. Streamlit does not allow an expander inside an
    expander, so the chunks are listed directly inside it.
    """
    if not source_docs:
        return

    citations = build_inline_citations(source_docs)
    if collapsed:
        with st.expander(EARLIER_SOURCES_LABEL, expanded=False):
            st.markdown(citations)
            _render_source_chunks(source_docs)
        return

    st.markdown("---\n**Sources:**\n\n" + citations)
    with st.expander(SOURCE_CHUNKS_LABEL):
        _render_source_chunks(source_docs)


def _latest_answer_index(messages: list, answering_now: bool) -> int | None:
    """
    Index of the answer whose sources are shown in full, or None.

    That is the last assistant message, unless a new question is being
    answered in this run: then every stored answer is already an earlier one,
    so the previous answer's sources collapse as soon as the next question is
    sent, not one rerun later.
    """
    if answering_now:
        return None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "assistant":
            return i
    return None


def _index_chunks(aid: str, chunks: list, progress_bar, base_pct: int = 60):
    """
    Embed and store chunks, creating the chat's store on first ingestion and
    appending afterwards. Shared by the document and repository paths so both
    get identical store lifecycle handling and embedding progress.
    """
    chat = st.session_state.chats[aid]
    total = max(len(chunks), 1)
    # Anything indexed after the example makes its "Try asking" hint stale.
    # (The example path sets the hint again once its own indexing finishes.)
    chat["example_hint_at"] = None

    def embed_progress(done, _total):
        pct = base_pct + int((done / total) * (99 - base_pct))
        progress_bar.progress(
            min(pct, 99), text=f"Embedding {min(done, total)}/{total} chunks\u2026"
        )

    if chat["chroma_dir"] is None:
        _, chroma_dir = create_chat_vector_store(chunks, progress_callback=embed_progress)
        chat["chroma_dir"] = chroma_dir
    else:
        append_to_vector_store(chunks, chat["chroma_dir"], progress_callback=embed_progress)
    # Recorded only once the chunks are stored: the chat's document set has
    # changed, so answers cached before this point no longer match its key.
    chat.setdefault("doc_digests", []).append(batch_digest(chunks))


def _new_chat():
    nid = str(uuid.uuid4())
    st.session_state.chats[nid] = _blank_chat()
    st.session_state.chat_order.insert(0, nid)
    st.session_state.active_id = nid


# ── Demo-key helpers ──────────────────────────────────────────────────────────

def _show_demo_counter(slot, user_key: str) -> None:
    """
    'Demo queries left' while the shared key is the one that would be used.

    Written into a placeholder at the top of the sidebar, and called again
    after each answer, so the count shown is never one query behind.
    """
    remaining = queries_remaining(user_key)
    if remaining is None or not shared_key_configured():
        slot.empty()
        return
    slot.caption(f"Demo queries left: {remaining} of {SHARED_QUERY_LIMIT}")


def _query_failure_message(exc: Exception, key_kind: str, own_key: str) -> str:
    """
    What the visitor sees when a query fails, as in AgentCrew: a quota
    refusal gets its own wording, the visitor's own key gets the provider's
    error text (with the key redacted), and the shared key gets a generic
    message, leaving the detail to the server log.
    """
    if is_quota_error(exc):
        return OWN_QUOTA_MESSAGE if key_kind == "own" else SHARED_QUOTA_MESSAGE
    if key_kind == "own":
        return f"Error generating answer: {redact(str(exc), own_key)}"
    return DEMO_UNAVAILABLE_MESSAGE


def _missing_key_message(user_key: str) -> str:
    """Why there is no key to use right now, in words the visitor can act on."""
    return DEMO_LIMIT_MESSAGE if limit_reached(user_key) else NO_KEY_MESSAGE


# ── Repository ingestion ──────────────────────────────────────────────────────

def _ingest_repository(aid: str, repo_url: str, token: str | None = None,
                       *, from_example: bool = False) -> bool:
    """
    Download, chunk and index one GitHub repository into chat ``aid``.

    Shared by the sidebar form and the "Try an example" chip, so both get the
    same duplicate check, progress bar and error handling. Renders into
    whichever container it is called from. ``from_example`` reads the
    bundled example tarball instead of calling GitHub.
    Returns True when a repository was indexed.
    """
    chat = st.session_state.chats[aid]
    chat.setdefault("repos", [])

    try:
        # Parse first: catches a bad URL with no network call at all.
        parsed = parse_repo_url(repo_url)
    except RepositoryError as exc:
        st.error(str(exc))
        return False

    already = [r for r in chat["repos"] if r.startswith(parsed.slug + "@")]
    if already:
        st.info(f"Already indexed in this chat: {already[0]}")
        return False

    progress_bar = st.progress(0, text="Resolving repository…")

    def on_phase(phase, current, _total):
        if phase == "resolve":
            progress_bar.progress(3, text="Resolving repository…")
        elif phase == "download":
            mb = current / (1024 * 1024)
            progress_bar.progress(
                min(35, 5 + int(mb * 3)),
                text=f"Downloading archive… {mb:.1f} MB",
            )
        elif phase == "read":
            progress_bar.progress(
                45, text=f"Reading files… {current} kept"
            )

    try:
        if from_example:
            progress_bar.progress(10, text="Reading the example repository…")
            docs, repo, ref, report = load_example_repository()
        else:
            docs, repo, ref, report = load_repository(
                repo_url, token=token, on_phase=on_phase,
            )

        progress_bar.progress(55, text="Chunking source files…")
        chunks = chunk_documents(docs)

        _index_chunks(aid, chunks, progress_bar, base_pct=60)

        label = repo.label(ref)
        chat["repos"].append(label)
        progress_bar.progress(100, text="Done!")

        skipped = report.skipped_total
        st.success(
            f"✅ Indexed **{label}**\n\n"
            f"{report.kept} file(s) → **{len(chunks)} chunks**"
            + (f" · {skipped} file(s) filtered out" if skipped else "")
        )
        if report.skipped:
            with st.expander("What was filtered out"):
                for reason, count in sorted(
                    report.skipped.items(), key=lambda kv: -kv[1]
                ):
                    st.caption(f"• {count} × {reason}")
        return True

    except RepositoryError as exc:
        # Expected, user-actionable failures: bad URL, private
        # repo, rate limit, oversized repo, nothing indexable.
        progress_bar.empty()
        st.error(str(exc))
    except Exception as exc:
        progress_bar.empty()
        st.error(f"Unexpected error ingesting repository: {exc}")
    return False


# ── Empty-state onboarding ────────────────────────────────────────────────────

def _queue_question(question: str) -> None:
    """Suggestion-chip callback: the rerun this click triggers asks the question."""
    st.session_state[PENDING_QUESTION] = question


def _render_onboarding(chat: dict, api_key: str | None, user_key: str) -> None:
    """
    Help for a visitor who brought nothing to upload.

    While this chat has nothing indexed, offer the example repository. Right
    after it is indexed, offer a question it can answer, until the visitor
    sends their next message.
    """
    if chat["chroma_dir"] is None:
        st.caption("Nothing to upload? Try an example:")
        with st.container(key="example_chips", horizontal=True, gap="small"):
            clicked = st.button(
                f"\U0001f419 Index {EXAMPLE_REPO_SLUG}",
                key="example_repo",
                help=EXAMPLE_REPO_HELP,
            )
        if not clicked:
            return
        if not api_key:
            st.warning(_missing_key_message(user_key))
        elif _ingest_repository(st.session_state.active_id, EXAMPLE_REPO_URL,
                                from_example=True):
            chat["example_hint_at"] = len(chat["messages"])
            st.rerun()   # redraw the sidebar's sources and status too
    elif chat.get("example_hint_at") == len(chat["messages"]):
        st.caption(f"{EXAMPLE_REPO_SLUG} is indexed. Try asking:")
        with st.container(key="example_chips", horizontal=True, gap="small"):
            st.button(
                EXAMPLE_QUESTION,
                key="example_question",
                on_click=_queue_question,
                args=(EXAMPLE_QUESTION,),
            )


def _forget_evicted_stores() -> None:
    """
    Detach any chat whose store the eviction policy deleted.

    Must run before anything opens a store: Chroma silently recreates a
    missing directory as an EMPTY store, and the chat would then answer "I
    don't have enough information" with nothing saying why. Instead the chat
    forgets its sources and shows STORE_CLEARED_MESSAGE once.
    """
    for chat in st.session_state.chats.values():
        if chat["chroma_dir"] and not store_exists(chat["chroma_dir"]):
            chat.update(
                chroma_dir=None, uploaded_files=[], repos=[], response_cache={},
                doc_digests=[], example_hint_at=None, store_cleared=True,
            )


# ── Bootstrap ─────────────────────────────────────────────────────────────────
_init()
_forget_evicted_stores()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:

    # Configuration. The demo-key controls are laid out like AgentCrew's: the
    # counter first, and the visitor's own key tucked into an expander, since
    # most visitors never need it.
    st.markdown("### \u2699\ufe0f Configuration")

    # Filled by _show_demo_counter(), which runs again after each answer.
    demo_counter = st.empty()

    with st.expander("Use your own API key"):
        user_gemini_key = st.text_input(
            "Gemini API key",
            type="password",
            key="own_gemini_key",
            help="Used only for this session. It is never written to disk or "
                 "logged. Get a free key at https://aistudio.google.com/apikey",
        )

    gemini_api_key = get_api_key(user_gemini_key)
    _show_demo_counter(demo_counter, user_gemini_key)

    model_name = st.selectbox(
        "Model",
        options=MODEL_OPTIONS,
        index=0,
    )

    st.divider()

    # New Chat
    if st.button("\u2795  New Chat", key="new_chat", width="stretch"):
        _new_chat()
        st.rerun()

    # Chat list with active highlighting
    if st.session_state.chat_order:
        st.markdown("**Chats**")
        for cid in st.session_state.chat_order:
            c      = st.session_state.chats[cid]
            active = cid == st.session_state.active_id
            title  = c["title"]
            if active:
                # Styled div — no click needed, already active
                st.markdown(
                    f'<div class="active-chat-item">\u25b6&nbsp;&nbsp;{title}</div>',
                    unsafe_allow_html=True,
                )
            else:
                if st.button(
                    f"\u00a0\u00a0\u00a0{title}",
                    key=f"sw_{cid}",
                    width="stretch",
                ):
                    st.session_state.active_id = cid
                    st.rerun()

    st.divider()

    # Upload Documents
    # ── Improvement 4 fix: unique key per chat ─────────────────────────────
    # When the active chat changes, Streamlit creates a new uploader widget
    # (blank) for the new chat's ID. This prevents documents from one chat
    # visually carrying over to another chat's uploader.
    aid_for_key = st.session_state.active_id

    st.markdown("**\U0001f4c1 Upload Documents**")
    st.caption(f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    uploaded_files = st.file_uploader(
        "Drop files here or click Browse",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"uploader_{aid_for_key}",    # unique per chat — resets on chat switch
    )

    process_btn = st.button(
        "\u26a1 Process Documents",
        disabled=not uploaded_files,
        width="stretch",
        type="primary",
    )

    if process_btn:
        if not gemini_api_key:
            st.error(_missing_key_message(user_gemini_key))
        else:
            aid         = st.session_state.active_id
            known_files = st.session_state.chats[aid]["uploaded_files"]

            new_uploads  = [f for f in uploaded_files if f.name not in known_files]
            already_have = [f.name for f in uploaded_files if f.name in known_files]

            if already_have:
                st.info(f"Already indexed, skipping: {', '.join(already_have)}")

            if not new_uploads:
                st.warning("No new documents to process.")
            else:
                with st.spinner(f"Processing {len(new_uploads)} file(s)\u2026"):
                    temp_paths, original_names = [], []
                    try:
                        for f in new_uploads:
                            suffix = os.path.splitext(f.name)[1]
                            with tempfile.NamedTemporaryFile(
                                delete=False, suffix=suffix
                            ) as tmp:
                                tmp.write(f.read())
                                temp_paths.append(tmp.name)
                                original_names.append(f.name)

                        progress_bar = st.progress(0, text="Reading pages\u2026")

                        def update_progress(current, total):
                            pct = int((current / total) * 80)
                            progress_bar.progress(
                                pct, text=f"Reading page {current}/{total}\u2026"
                            )

                        docs = load_documents(temp_paths, progress_callback=update_progress)

                        for doc in docs:
                            for tp, on in zip(temp_paths, original_names):
                                if doc.metadata.get("source") == tp:
                                    doc.metadata["source"] = on
                                    break

                        progress_bar.progress(85, text="Chunking text\u2026")
                        chunks = chunk_documents(docs)

                        # Shared with the repository path: creates the store on
                        # first ingestion, appends afterwards, reports progress.
                        _index_chunks(aid, chunks, progress_bar, base_pct=88)

                        st.session_state.chats[aid]["uploaded_files"].extend(original_names)

                        progress_bar.progress(100, text="Done!")
                        n_docs = len(st.session_state.chats[aid]["uploaded_files"])
                        st.success(
                            f"\u2705 Indexed **{len(chunks)} new chunks**.\n"
                            f"This chat now has **{n_docs} document(s)** searchable."
                        )

                    except Exception as e:
                        st.error(f"Failed to process documents: {e}")
                    finally:
                        # Also on failure: on Cloud Run /tmp is memory, so a
                        # copy left behind by a file that failed to parse
                        # would stay for the life of the instance.
                        for p in temp_paths:
                            try:
                                os.unlink(p)
                            except FileNotFoundError:
                                pass

    st.divider()

    # ── GitHub repository ingestion ──────────────────────────────────────────
    # Deliberately a separate control from the file uploader: the inputs, the
    # failure modes and the time they take are all different, and merging them
    # would hide a multi-minute network operation behind a "Process" button.
    st.markdown("**\U0001f419 Add GitHub Repository**")
    st.caption(
        "Public repositories. Source and docs are indexed; build output, "
        "lockfiles, binaries and generated files are skipped."
    )

    repo_url = st.text_input(
        "GitHub repository URL",
        placeholder="https://github.com/owner/repo",
        label_visibility="collapsed",
        key=f"repo_url_{aid_for_key}",
    )
    with st.expander("Private repo or rate-limited?"):
        github_token = st.text_input(
            "GitHub personal access token (optional)",
            type="password",
            help="Raises the GitHub API limit from 60 to 5,000 requests/hour. "
                 "Never stored — used only for this request.",
            key=f"gh_token_{aid_for_key}",
        )

    repo_btn = st.button(
        "\U0001f4e5 Ingest Repository",
        disabled=not repo_url,
        width="stretch",
    )

    if repo_btn:
        if not gemini_api_key:
            st.error(_missing_key_message(user_gemini_key))
        else:
            _ingest_repository(
                st.session_state.active_id, repo_url, token=(github_token or None)
            )

    st.divider()

    # Active Documents list
    active_chat = _active()
    st.markdown("**\U0001f4cb Active Sources**")
    active_repos = active_chat.get("repos", [])
    if active_chat["uploaded_files"] or active_repos:
        for fname in active_chat["uploaded_files"]:
            st.caption(f"\u2022 {fname}  ·  {doc_type_label(fname)}")
        for label in active_repos:
            st.caption(f"\u2022 {label}  ·  \U0001f419 Repository")
    else:
        st.caption("Nothing indexed yet — you can still chat, or add a document "
                   "or GitHub repository for grounded answers.")

    st.divider()

    # ── Status Indicator ─────────────────────────────────────────────────────
    # "No documents" is now a green ready state, not an amber warning —
    # casual conversation and general questions work without any upload.
    st.markdown("**\U0001f4e1 System Status**")
    if not gemini_api_key:
        status_html = (
            '<div class="status-box-warn">\U0001f7e1 <b>Waiting</b><br>'
            "Add a Gemini key under 'Use your own API key' to begin.</div>"
        )
    elif not active_chat["chroma_dir"]:
        status_html = (
            '<div class="status-box">\U0001f7e2 <b>Ready to Chat</b><br>'
            f'Model: {model_name}<br>'
            'Nothing indexed yet \u2014 add a document or repository for cited answers.</div>'
        )
    else:
        stats   = get_store_stats(active_chat["chroma_dir"])
        total   = stats.get("total_chunks", 0)
        n_docs  = len(active_chat["uploaded_files"])
        n_repos = len(active_chat.get("repos", []))
        n_files = len(stats.get("per_doc", {}))
        source_line = f"Documents: {n_docs} indexed"
        if n_repos:
            source_line += f"<br>Repositories: {n_repos} ({n_files} files)"
        status_html = (
            '<div class="status-box">\U0001f7e2 <b>Ready</b><br>'
            f'{source_line}<br>'
            f'Chunks in store: {total}<br>'
            f'Model: {model_name}</div>'
        )
    st.markdown(status_html, unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("Hybrid-Retrieval RAG for Documents & Code Repositories")
st.caption("Chat naturally, or upload documents in the sidebar for grounded, cited answers.")

active_chat = _active()

if active_chat.pop("store_cleared", False):
    st.info(STORE_CLEARED_MESSAGE)

# st.chat_input is pinned to the bottom of the page wherever it is called.
# Calling it before the history means this run already knows whether a
# question arrived (typed, or queued by a suggestion chip), so the onboarding
# chips can be skipped. Same pattern as AgentCrew.
submitted = st.chat_input("Ask a question, or just say hello…")
user_question = submitted or st.session_state.pop(PENDING_QUESTION, None)

# A question that cannot be answered (no key) adds no answer, so it must not
# collapse the latest one.
latest_answer = _latest_answer_index(active_chat["messages"],
                                     answering_now=bool(user_question and gemini_api_key))
for idx, msg in enumerate(active_chat["messages"]):
    if msg["role"] == "user":
        _render_user_message(msg["content"])
    else:
        # Plain container, not st.chat_message: chat_message always renders an
        # avatar and there is no supported way to suppress it. Hiding it with
        # CSS would mean targeting Streamlit's internal test IDs, which change
        # between releases. A container gives the same grouping with no chrome.
        with st.container():
            st.markdown(without_images(msg["content"]))
            # .get() so messages stored before sources were persisted, and
            # error messages (which carry none), still replay cleanly.
            # Only the latest answer's sources are shown in full; each earlier
            # answer keeps its own in a closed "Sources" expander beneath it.
            _render_sources(msg.get("sources") or [], collapsed=idx != latest_answer)

# ── Chat input ────────────────────────────────────────────────────────────────
if user_question:
    key_kind = "own" if (user_gemini_key or "").strip() else "shared"
    started = time.perf_counter()
    gemini_calls = CallCounter()

    if not gemini_api_key:
        st.warning(_missing_key_message(user_gemini_key))
        log_query("demo_limit" if limit_reached(user_gemini_key) else "no_key",
                  key_kind, model_name, 0.0, 0)
    else:
        # No blocking check on chroma_dir here — build_rag_chain accepts
        # chroma_dir=None and routes every message through the conversational
        # path when this chat has no documents uploaded yet.
        aid = st.session_state.active_id

        # ── Improvement 2: LLM-generated title on first message ───────────────
        if not st.session_state.chats[aid]["messages"]:
            gemini_calls()          # _generate_title makes exactly one call
            st.session_state.chats[aid]["title"] = _generate_title(
                user_question, gemini_api_key, model_name
            )

        st.session_state.chats[aid]["messages"].append(
            {"role": "user", "content": user_question}
        )
        _render_user_message(user_question)

        with st.container():          # see replay loop: avoids the avatar
            try:
                chat  = st.session_state.chats[aid]
                cache = chat["response_cache"]
                # Keyed by chat, the chat's document set and the question; a
                # follow-up that leans on earlier turns bypasses the cache
                # entirely (src/response_cache.py).
                use_cache = is_cacheable(user_question, has_history=bool(chat["lc_history"]))
                key = cache_key(aid, document_set_hash(chat.get("doc_digests", [])),
                                user_question)

                if use_cache and key in cache:
                    status      = "cached"
                    answer      = cache[key]["answer"]
                    source_docs = cache[key]["source_docs"]
                    st.caption("\U0001f5c4️ *(retrieved from session cache)*")
                else:
                    with st.spinner("Searching documents and generating answer…"):
                        chain = build_rag_chain(
                            gemini_api_key,
                            model_name,
                            st.session_state.chats[aid]["chroma_dir"],
                        )
                        result = chain.invoke({
                            "input":          user_question,
                            "chat_history":   st.session_state.chats[aid]["lc_history"],
                            "on_gemini_call": gemini_calls,
                        })
                        status      = "ok"
                        answer      = result["answer"]
                        source_docs = result["context"]
                        if use_cache:
                            cache[key] = {"answer": answer, "source_docs": source_docs}
                        # Only a completed answer counts. A failure or a quota
                        # refusal raises before this line, so it never uses up
                        # one of the visitor's demo queries.
                        increment_query_count(user_gemini_key)
                        _show_demo_counter(demo_counter, user_gemini_key)

                st.markdown(without_images(answer))

                _render_sources(source_docs)

                # Sources are stored ON the message, not in a single "latest
                # answer" variable, so every turn keeps its own citations for
                # the life of the conversation.
                st.session_state.chats[aid]["messages"].append(
                    {"role": "assistant", "content": answer,
                     "sources": list(source_docs or [])}
                )
                st.session_state.chats[aid]["lc_history"].extend([
                    HumanMessage(content=user_question),
                    AIMessage(content=answer),
                ])
                log_query(status, key_kind, model_name,
                          time.perf_counter() - started, gemini_calls.count)

            except Exception as e:
                quota = is_quota_error(e)
                message = _query_failure_message(e, key_kind, user_gemini_key)
                if quota:
                    st.warning(message)
                else:
                    st.error(message)
                log_query("quota" if quota else "error", key_kind, model_name,
                          time.perf_counter() - started, gemini_calls.count, error=e)
                st.session_state.chats[aid]["messages"].append(
                    {"role": "assistant", "content": message, "sources": []}
                )
else:
    # No question this run: offer the example repository (or, right after it
    # is indexed, a question to ask about it) so a visitor who brought nothing
    # is never left facing an empty page.
    _render_onboarding(active_chat, gemini_api_key, user_gemini_key)
