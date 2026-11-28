import datetime
import json
import os
import time
import uuid

from langchain_chroma import Chroma
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION & STORAGE HELPERS
# ============================================================
st.set_page_config(
    page_title="AI Content Management - TBIC",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_FILE = "content_store.json"
METADATA_FILE = "kb_metadata.json"
WEBSITE_DATA_FILE = "published_website.json"
UPLOADS_DIR = "uploads"

DEFAULT_PAGE_CONTENTS = {
    "Home": {
        "Hero Title": "Supporting the Brain Injury Community",
        "Hero Subtitle": "Empowering individuals, families, and carers through connection and resources.",
        "Welcome Body": "Welcome to TBIC. We provide structured support, workshops, and community events across NSW."
    },
    "Support Services": {
        "Section Title": "Our Support Programs",
        "Intro Text": "We offer personalized guidance, peer support groups, and navigation assistance for NDIS participants.",
        "Call to Action": "Get in touch with our support coordinators today."
    },
    "FAQs": {
        "Page Header": "Frequently Asked Questions",
        "Sub Header": "Find answers regarding membership, volunteering, and event schedules.",
        "Contact Note": "Have more questions? Reach out to our team directly."
    }
}


def sync_published_website_data(page_contents=None, content_items=None):
    """Exports approved website pages + published posts into published_website.json for the client website."""
    existing_data = {}
    if os.path.exists(WEBSITE_DATA_FILE):
        try:
            with open(WEBSITE_DATA_FILE, "r") as f:
                existing_data = json.load(f)
        except Exception:
            existing_data = {}

    pages = page_contents if page_contents is not None else existing_data.get("pages", DEFAULT_PAGE_CONTENTS)
    items = content_items if content_items is not None else st.session_state.get("content_items", load_content_items())

    published_posts = [
        {
            "id": item.get("id"),
            "title": item.get("title", "Untitled"),
            "format": item.get("format", "Website Article"),
            "audience": item.get("audience", "General Public"),
            "content": item.get("content", ""),
            "image_path": item.get("image_path", ""),
            "date": item.get("published_at") or item.get("date", "")
        }
        for item in items
        if item.get("status") == "Published"
    ]

    payload = {
        "last_updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pages": pages,
        "published_posts": published_posts
    }

    with open(WEBSITE_DATA_FILE, "w") as f:
        json.dump(payload, f, indent=4)
    return payload


def load_page_contents():
    """Loads persisted website page blocks from published_website.json."""
    if os.path.exists(WEBSITE_DATA_FILE):
        try:
            with open(WEBSITE_DATA_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, dict) and "pages" in data:
                    return data["pages"]
        except Exception:
            pass
    sync_published_website_data(page_contents=DEFAULT_PAGE_CONTENTS)
    return DEFAULT_PAGE_CONTENTS.copy()


PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "tbic_knowledge"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1:8b"


def load_content_items():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if "id" not in item:
                            item["id"] = str(uuid.uuid4())
                    return data
        except Exception:
            return []
    return []


def save_content_items(items):
    """Saves content items permanently to a local JSON file."""
    try:
        with open(DATA_FILE, "w") as f:
            json.dump(items, f, indent=4)
        print(f"Successfully saved {len(items)} items to {DATA_FILE}")
    except Exception as e:
        print(f"Error saving file: {e}")

def update_content_item_by_id(item_id, updates):
    """Updates a matching content item in session_state and persists to content_store.json."""
    if "content_items" not in st.session_state:
        st.session_state["content_items"] = load_content_items()

    updated = False
    for item in st.session_state["content_items"]:
        if item.get("id") == item_id:
            item.update(updates)
            item["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            if updates.get("status") == "Published" and "published_at" not in item:
                item["published_at"] = item["updated_at"]
            updated = True
            break

    if updated:
            save_content_items(st.session_state["content_items"])
            sync_published_website_data(content_items=st.session_state["content_items"])
    return updated

def save_uploaded_image(uploaded_file):
    """Saves uploaded image permanently to a local uploads/ directory and returns the path."""
    os.makedirs("uploads", exist_ok=True)
    file_path = os.path.join("uploads", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def load_kb_metadata():
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_kb_metadata(docs):
    with open(METADATA_FILE, "w") as f:
        json.dump(docs, f, indent=4)


# Initialize session state from disk
if "content_items" not in st.session_state:
    st.session_state["content_items"] = load_content_items()

# ============================================================
# 2. LOAD EXTERNAL CSS FILE
# ============================================================
def local_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"Stylesheet '{file_name}' not found. Ensure it is in the same folder.")


local_css("style.css")

# ============================================================
# 3. INITIALIZE RAG MODELS & VECTORSTORE (UNIFIED & CACHED)
# ============================================================
@st.cache_resource
def get_vector_store():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR
    )


@st.cache_resource
def get_llm():
    return OllamaLLM(model=LLM_MODEL, temperature=0.3)


vectorstore = get_vector_store()
llm = get_llm()


def delete_doc_from_vector_store(file_name):
    """Deletes all chunks belonging to a specific source file from ChromaDB."""
    try:
        vector_db = get_vector_store()
        existing = vector_db.get(where={"source_file": file_name})
        ids_to_delete = existing.get("ids", []) if isinstance(existing, dict) else []
        if ids_to_delete:
            vector_db.delete(ids=ids_to_delete)
        return len(ids_to_delete)
    except Exception as e:
        print(f"Error deleting vectors for {file_name}: {e}")
        return 0


def process_and_store_files(uploaded_files):
    """Loads, chunks, deduplicates, and embeds uploaded files into ChromaDB."""
    temp_dir = "./temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    per_file_counts = {}

    for file in uploaded_files:
        delete_doc_from_vector_store(file.name)

        file_path = os.path.join(temp_dir, file.name)
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())

        ext = os.path.splitext(file.name)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            if os.path.exists(file_path):
                os.remove(file_path)
            continue

        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)

        for idx, chunk in enumerate(chunks):
            chunk.metadata = {
                **(chunk.metadata or {}),
                "source_file": file.name,
                "chunk_index": idx
            }

        if chunks:
            vector_db = get_vector_store()
            vector_db.add_documents(chunks)

        per_file_counts[file.name] = len(chunks)

        if os.path.exists(file_path):
            os.remove(file_path)

    return per_file_counts


def generate_draft_with_rag(prompt_query):
    """Queries ChromaDB for relevant TBIC chunks and generates a grounded draft."""
    vector_db = get_vector_store()
    model = get_llm()

    try:
        retrieved_docs = vector_db.similarity_search(prompt_query, k=4)
    except Exception:
        retrieved_docs = []

    if retrieved_docs:
        formatted_sources = []
        for doc in retrieved_docs:
            src_name = doc.metadata.get("source_file", "TBIC Knowledge Base")
            page_num = doc.metadata.get("page")
            header = f"[{src_name} - Page {page_num + 1}]" if isinstance(page_num, int) else f"[{src_name}]"
            formatted_sources.append(f"{header}\n{doc.page_content}")
        context_text = "\n\n---\n\n".join(formatted_sources)
    else:
        context_text = "No matching documents found in the TBIC Knowledge Base. Write clearly and flag anything requiring staff verification."

    rag_prompt = f"""You are a content writer for The Brain Injury Community (TBIC).
Use the TBIC Reference Context below as your primary source of truth. Do not invent organizational policies, dates, or services not supported by the context.

TBIC Reference Context:
{context_text}

Task Instructions:
{prompt_query}
"""
    result = model.invoke(rag_prompt)
    return result, retrieved_docs

# ============================================================
# 4. TOP NAVIGATION HEADER (LOGO, SEARCH BAR, USER POP-OVER)
# ============================================================
nav_spacer, header_logo, header_search, header_user = st.columns([0.4, 1.6, 4.5, 2])

with header_logo:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px;">
            <div style="background-color: #008A90; color: white; font-weight: 800; font-size: 12px; padding: 6px 8px; border-radius: 6px; line-height: 1;">
                TBIC
            </div>
            <div>
                <div style="font-weight: 800; font-size: 14px; color: #0F172A; line-height: 1.1;">The Brain Injury</div>
                <div style="font-size: 12px; color: #64748B;">Community</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with header_search:
    st.text_input(
        "Search",
        placeholder="🔍 Search articles, drafts, members, or research proposals...",
        label_visibility="collapsed"
    )

with header_user:
    u_col1, u_col2 = st.columns([1, 2.5])
    with u_col1:
        st.markdown('<div class="user-avatar">AD</div>', unsafe_allow_html=True)
    with u_col2:
        with st.popover("Alex Dawson ▾", use_container_width=True):
            st.markdown("**Alex Dawson**")
            st.caption("Administrator")
            st.divider()
            if st.button("🚪 Log Out", use_container_width=True):
                st.toast("Logged out successfully!")

st.markdown("<hr style='margin: 12px 0 24px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 24px; padding: 0 8px;">
            <div style="background-color: #008A90; color: white; font-weight: 800; font-size: 11px; padding: 8px 6px; border-radius: 6px; line-height: 1; text-align: center;">
                TBIC
            </div>
            <div>
                <div style="font-weight: 700; font-size: 14px; color: #FFFFFF;">The Brain Injury</div>
                <div style="font-size: 13px; color: #CBD5E1;">Community</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    nav_selection = st.radio(
        "Menu",
        options=[
            "▦  Dashboard",
            "✨  AI Content Assistant",
            "Content Hub",
            "🌐  Published",
            "📖  Knowledge Base",
            "🖼  Media Library",
            "Website Page Manager",
            "Social Scheduler",
            "Site Modules & Campaigns",
            "Settings & RBAC",
            "⚙  Settings"
        ],
        label_visibility="collapsed"
    )
    st.sidebar.divider()
    st.sidebar.caption("System Status: **Connected to ChromaDB**")
    st.sidebar.caption("User Role: **Administrator**")

    st.markdown("<div style='height: 160px;'></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="background-color: #1B455C; border-radius: 10px; padding: 14px; margin-top: auto;">
            <div style="font-weight: 600; font-size: 13px; color: #FFFFFF;">Local AI Available</div>
            <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">Llama 3.1 via Ollama</div>
            <div style="font-size: 12px; color: #94A3B8;">RAG knowledge enabled</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ============================================================
# 6. AI CONTENT ASSISTANT PAGE RENDERER (BACKEND CONNECTED)
# ============================================================
def render_ai_content_assistant():
    st.markdown(
        """
        <style>
        .stSelectbox label,
        .stTextInput label,
        .stTextArea label,
        div[data-testid="stMarkdownContainer"] p label {
            color: #1E293B !important;
            font-weight: 700 !important;
            font-size: 14px !important;
        }

        ::placeholder,
        input::placeholder,
        textarea::placeholder {
            color: #64748B !important;
            opacity: 1 !important;
        }

        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] span,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stMarkdownContainer"] h1,
        div[data-testid="stMarkdownContainer"] h2,
        div[data-testid="stMarkdownContainer"] h3,
        div[data-testid="stMarkdownContainer"] h4,
        div[data-testid="stMarkdownContainer"] strong {
            color: #1E293B !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>AI Content Assistant</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Create a draft using approved TBIC information from the local knowledge base.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    col_input, col_preview = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown("<h3 style='color: #1E293B; font-weight: 700;'>📝 Prompt Setup</h3>", unsafe_allow_html=True)

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            content_type = st.selectbox(
                "Document Format",
                ["Website Article", "Website Introduction", "Newsletter", "Social Media Post", "Event Announcement"]
            )
        with f_col2:
            target_audience = st.selectbox(
                "Target Audience",
                ["Support Coordinators", "Participants & Families", "General Public", "Healthcare Professionals"]
            )

        editorial_style = st.selectbox(
            "Editorial Style",
            ["Accessible & Plain Language", "Professional & Clinical", "Warm & Community-Focused"]
        )

        working_title = st.text_input(
            "Working Title",
            placeholder="Example: Bio Workshop Language"
        )

        question = st.text_area(
            "Content Directives & Subject Matter",
            placeholder="Example: Create a short introduction about validating language used during the workshop.",
            height=140
        )

        st.markdown(
            """
            <div class="alert-callout">
                <div>
                    <div style="color: #008A90; font-weight: 700; font-size: 14px;">✓ Use approved TBIC knowledge</div>
                    <div style="color: #475569; font-size: 13px; margin-top: 2px;">The AI will search ChromaDB (nomic-embed-text) before generating with Llama 3.1.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("✨ Generate Draft", type="primary", use_container_width=True):
            if not question.strip():
                st.warning("Please enter your content directives or subject matter.")
            else:
                with st.spinner("Retrieving TBIC information and generating content via Llama 3.1..."):
                    try:
                        full_prompt_query = f"""You are an expert content writer. Write a comprehensive, detailed, and complete draft based on the following instructions:

Document Format: {content_type}
Target Audience: {target_audience}
Editorial Style: {editorial_style}
Working Title: {working_title if working_title else 'Untitled'}

Directives:
{question}

Please provide thorough explanations, key takeaways, and structured paragraphs. Do not truncate or keep it overly brief.
"""
                        response_text, retrieved_docs = generate_draft_with_rag(full_prompt_query)

                        st.session_state["generated_response"] = response_text
                        st.session_state["retrieved_context"] = [doc.page_content for doc in retrieved_docs]
                        st.session_state["active_title"] = working_title if working_title else content_type
                        st.session_state["active_format"] = content_type
                        st.session_state["active_audience"] = target_audience
                        st.session_state["is_saved"] = False

                        st.toast("Draft generated successfully!", icon="🎉")

                    except Exception as e:
                        st.error(f"Error connecting to Ollama/ChromaDB: {str(e)}")

        st.caption("🔒 AI-generated content is a draft and must be reviewed before publishing.")

    with col_preview:
        st.markdown("<h3 style='color: #1E293B; font-weight: 700;'>👁️ Draft Preview</h3>", unsafe_allow_html=True)

        if "generated_response" in st.session_state:
            if st.session_state.get("is_saved", False):
                st.success("✅ This draft is saved in Content Hub!")

            with st.container(border=True):
                st.markdown(st.session_state["generated_response"])

            with st.expander("📚 View Retrieved TBIC Sources"):
                context_docs = st.session_state.get("retrieved_context", [])
                if isinstance(context_docs, list) and len(context_docs) > 0:
                    for idx, src in enumerate(context_docs):
                        st.caption(f"**Source Passage {idx + 1}:**")
                        st.info(src)
                else:
                    st.write(context_docs if context_docs else "No context retrieved.")

            st.divider()

            btn_col1, btn_col2 = st.columns([1, 1])
            with btn_col1:
                save_disabled = st.session_state.get("is_saved", False)
                if st.button("📥 Save to Content Hub", type="primary", use_container_width=True, disabled=save_disabled):
                    if "content_items" not in st.session_state:
                        st.session_state["content_items"] = load_content_items()

                    new_item = {
                        "id": str(uuid.uuid4()),
                        "title": st.session_state.get("active_title", "Untitled Draft"),
                        "format": st.session_state.get("active_format", "Website Article"),
                        "audience": st.session_state.get("active_audience", "General Public"),
                        "content": st.session_state["generated_response"],
                        "sources": st.session_state.get("retrieved_context", []),
                        "status": "Draft",
                        "date": datetime.date.today().strftime("%Y-%m-%d")
                    }
                    st.session_state["content_items"].append(new_item)
                    save_content_items(st.session_state["content_items"])

                    st.session_state["is_saved"] = True
                    st.toast("Saved to Content Hub!", icon="✅")
                    st.rerun()

            with btn_col2:
                if st.button("🗑️ Discard Draft", use_container_width=True):
                    for key in ["generated_response", "retrieved_context", "is_saved"]:
                        if key in st.session_state:
                            del st.session_state[key]
                    st.toast("Draft discarded.", icon="🧹")
                    st.rerun()
        else:
            with st.container(border=True):
                st.info("Fill out the setup form on the left and click **Generate Draft** to view the output here.")


# ============================================================
# 7. CONTENT HUB & WORKSPACE RENDERER
# ============================================================
def render_content_hub():
    st.markdown(
        """
        <style>
        .main div[data-testid="stMarkdownContainer"] p,
        .main div[data-testid="stMarkdownContainer"] span,
        .main div[data-testid="stMarkdownContainer"] li,
        .main div[data-testid="stMarkdownContainer"] h1,
        .main div[data-testid="stMarkdownContainer"] h2,
        .main div[data-testid="stMarkdownContainer"] h3,
        .main div[data-testid="stMarkdownContainer"] h4,
        .main div[data-testid="stMarkdownContainer"] strong {
            color: #1E293B !important;
        }

        .status-badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 12px;
            transition: all 0.2s ease-in-out;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
        }

        .status-badge:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
            cursor: pointer;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>Content Hub & Workspace</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Review, edit text live, attach media assets, and manage post status from creation to publication.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if "content_items" not in st.session_state:
        st.session_state["content_items"] = load_content_items()

    items = st.session_state["content_items"]

    if not items:
        with st.container(border=True):
            st.info("📭 No content items available. Use the **AI Content Assistant** to generate and save your first draft!")
        return

    tab_active, tab_approved, tab_scheduled, tab_published = st.tabs([
        "📝 Active",
        "✅ Approved",
        "⏰ Scheduled",
        "🌐 Published"
    ])

    with tab_active:
        active_items = [d for d in items if d.get("status", "Draft") not in ["Approved", "Scheduled", "Published"]]
        if not active_items:
            st.success("🎉 No active drafts found. Generate a new one using the AI Content Assistant!")
        else:
            _render_single_page_workspace(active_items, key_prefix="active")

    with tab_approved:
        approved_items = [d for d in items if d.get("status") == "Approved"]
        if not approved_items:
            st.info("No approved items waiting for scheduling or publication.")
        else:
            _render_single_page_workspace(approved_items, key_prefix="approved")

    with tab_scheduled:
        scheduled_items = [d for d in items if d.get("status") == "Scheduled"]
        if not scheduled_items:
            st.info("No items currently scheduled.")
        else:
            for idx, item in enumerate(scheduled_items):
                target_id = item.get("id", idx)
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        st.markdown(f"<h4 style='color: #0F172A; margin: 0;'>{item.get('title', 'Untitled')}</h4>", unsafe_allow_html=True)
                        st.markdown(f"<span style='color: #64748B; font-size: 13px;'>Scheduled for: {item.get('scheduled_for', 'N/A')}</span>", unsafe_allow_html=True)
                    with c2:
                        st.markdown("<span class='status-badge' style='background-color: #FEF3C7; color: #92400E;'>Scheduled</span>", unsafe_allow_html=True)

                    with st.expander("✏️ Edit & View Content"):
                        col_editor, col_sidebar = st.columns([3, 2])

                        with col_editor:
                            updated_title = st.text_input("Title", value=item.get('title', ''), key=f"sched_title_{target_id}")
                            updated_content = st.text_area("Content", value=item.get('content', ''), height=200, key=f"sched_content_{target_id}")

                            st.markdown("**Scheduled Date/Time**")
                            sch_col1, sch_col2 = st.columns(2)
                            with sch_col1:
                                new_sched_date = st.date_input("Date", key=f"sched_date_{target_id}")
                            with sch_col2:
                                new_sched_time = st.time_input("Time", key=f"sched_time_{target_id}")
                            updated_schedule = f"{new_sched_date} at {new_sched_time.strftime('%H:%M')}"

                        with col_sidebar:
                            st.markdown("<h4 style='color: #0F172A; font-weight: 700; font-size: 14px; margin-bottom: 8px;'>🖼️ Media & Assets</h4>", unsafe_allow_html=True)
                            uploaded_image = st.file_uploader(
                                "Upload Cover Image",
                                type=["png", "jpg", "jpeg"],
                                key=f"sched_file_uploader_{target_id}"
                            )

                            if uploaded_image is not None:
                                saved_path = save_uploaded_image(uploaded_image)
                                item["image_path"] = saved_path

                            if item.get("image_path") and os.path.exists(item["image_path"]):
                                st.image(item["image_path"], caption="Current Cover Image", use_container_width=True)

                        if st.button("💾 Save Scheduled Edits", key=f"sched_save_{target_id}", type="primary"):
                            item['title'] = updated_title
                            item['content'] = updated_content
                            item['scheduled_for'] = updated_schedule
                            save_content_items(st.session_state["content_items"])
                            st.toast("Scheduled edits saved successfully!", icon="✅")
                            st.rerun()

    with tab_published:
        published_items = [d for d in items if d.get("status") == "Published"]
        if not published_items:
            st.info("No published posts found.")
        else:
            for item in published_items:
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        st.markdown(f"<h4 style='color: #0F172A; margin: 0;'>{item.get('title', 'Untitled')}</h4>", unsafe_allow_html=True)
                        st.markdown(f"<span style='color: #64748B; font-size: 13px;'>Format: {item.get('format', 'N/A')}</span>", unsafe_allow_html=True)
                    with c2:
                        st.markdown("<span class='status-badge' style='background-color: #DCFCE7; color: #166534;'>Published</span>", unsafe_allow_html=True)

                    with st.expander("View Live Content"):
                        st.markdown(f"<div style='color: #334155; line-height: 1.6;'>{item.get('content', '')}</div>", unsafe_allow_html=True)


def _render_single_page_workspace(draft_list, key_prefix="workspace"):
    if not draft_list:
        return

    item_ids = [d.get("id") for d in draft_list]

    selected_id = st.selectbox(
        "Select Content Item to Edit & Review:",
        options=item_ids,
        format_func=lambda i_id: next((f"[{d.get('status', 'Draft')}] {d.get('title', 'Untitled')}" for d in draft_list if d.get("id") == i_id), "Untitled"),
        key=f"selectbox_{key_prefix}"
    )

    selected_draft = next((d for d in draft_list if d.get("id") == selected_id), draft_list[0])
    target_id = selected_draft.get("id")

    st.markdown("<br>", unsafe_allow_html=True)

    col_editor, col_sidebar = st.columns([3, 2])

    with col_editor:
        st.markdown("<h4 style='color: #0F172A; font-weight: 700; margin-bottom: 8px;'>✏️ Live Text Editor</h4>", unsafe_allow_html=True)

        is_approved = selected_draft.get("status") == "Approved"
        is_scheduled = selected_draft.get("status") == "Scheduled"

        if is_approved:
            st.markdown(
                """
                <div style="background-color: #f0f2f6; padding: 12px; border-radius: 8px; color: #000000; margin-bottom: 16px;">
                    <strong>🔒 This draft is Approved and locked for review.</strong>
                </div>
                """,
                unsafe_allow_html=True
            )
            updated_title = selected_draft.get("title", "")
            updated_content = selected_draft.get("content", "")

            st.markdown(f"<div style='color: #000000;'><strong>Title:</strong><br>{updated_title}</div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"<div style='color: #000000;'><strong>Content:</strong><br>{updated_content}</div>", unsafe_allow_html=True)
        else:
            updated_title = st.text_input("Content Title", value=selected_draft.get("title", ""), key=f"title_input_{key_prefix}_{target_id}")
            updated_content = st.text_area(
                "Draft Content (Markdown Supported)",
                value=selected_draft.get("content", ""),
                height=340,
                key=f"content_area_{key_prefix}_{target_id}"
            )

            selected_draft["title"] = updated_title
            selected_draft["content"] = updated_content

        if is_scheduled:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<h4 style='color: #0F172A; font-size: 14px; font-weight: 700; margin-bottom: 4px;'>📅 Edit Schedule Date & Time</h4>", unsafe_allow_html=True)

            sch_col1, sch_col2 = st.columns(2)
            with sch_col1:
                new_sched_date = st.date_input("Scheduled Date", key=f"edit_sched_date_{key_prefix}_{target_id}")
            with sch_col2:
                new_sched_time = st.time_input("Scheduled Time", key=f"edit_sched_time_{key_prefix}_{target_id}")

            selected_draft["scheduled_for"] = f"{new_sched_date} at {new_sched_time.strftime('%H:%M')}"

    with col_sidebar:
        st.markdown("<h4 style='color: #0F172A; font-weight: 700; margin-bottom: 8px;'>🖼️ Media & Post Assets</h4>", unsafe_allow_html=True)

        uploaded_image = st.file_uploader(
            "Upload Cover Image",
            type=["png", "jpg", "jpeg"],
            key=f"file_uploader_{key_prefix}_{target_id}"
        )

        if uploaded_image is not None:
            saved_path = save_uploaded_image(uploaded_image)
            selected_draft["image_path"] = saved_path
            for master_item in st.session_state["content_items"]:
                if master_item.get("id") == target_id:
                    master_item["image_path"] = saved_path
                    break

        if selected_draft.get("image_path") and os.path.exists(selected_draft["image_path"]):
            st.image(selected_draft["image_path"], caption="Current Cover Image", use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h4 style='color: #0F172A; font-weight: 700; margin-bottom: 8px;'>🔍 Grounding Sources</h4>", unsafe_allow_html=True)

        with st.expander("View ChromaDB Grounding Context"):
            sources = selected_draft.get("sources", ["Source context grounded via local ChromaDB index."])
            if isinstance(sources, list):
                for s in sources:
                    st.info(s)
            else:
                st.info(sources)

    st.markdown("<br>", unsafe_allow_html=True)

    if is_approved:
        act1, act3, act4, act5 = st.columns(4)
    else:
        act1, act2, act3, act4, act5 = st.columns(5)

    with act1:
        save_label = "💾 Save Scheduled Edits" if is_scheduled else "💾 Save Edits"

        if st.button(save_label, key=f"btn_save_{key_prefix}_{target_id}", use_container_width=True):
            if selected_draft.get("status") == "Approved":
                st.toast("Cannot edit: This draft is Approved and locked.", icon="⚠️")
            else:
                patch = {
                    "title": updated_title,
                    "content": updated_content,
                }
                if "image_path" in selected_draft:
                    patch["image_path"] = selected_draft["image_path"]
                if is_scheduled and "scheduled_for" in selected_draft:
                    patch["scheduled_for"] = selected_draft["scheduled_for"]

                update_content_item_by_id(target_id, patch)
                st.toast("Edits saved successfully!", icon="✅")
                st.rerun()

    if not is_approved:
        with act2:
            if st.button("✅ Approve", key=f"btn_approve_{key_prefix}_{target_id}", use_container_width=True):
                update_content_item_by_id(target_id, {
                    "title": updated_title,
                    "content": updated_content,
                    "status": "Approved"
                })
                st.toast("Marked as Approved!", icon="🎉")
                st.rerun() 

    with act3:
        st.download_button(
            label="📥 Export Text",
            data=f"# {updated_title}\n\n{updated_content}",
            file_name=f"{updated_title.replace(' ', '_').lower()}.txt",
            mime="text/plain",
            key=f"btn_export_{key_prefix}_{target_id}",
            use_container_width=True
        )

    with act4:
        with st.popover("📅 Schedule", use_container_width=True):
            sched_date = st.date_input("Date", key=f"popover_sched_date_{key_prefix}_{target_id}")
            sched_time = st.time_input("Time", key=f"popover_sched_time_{key_prefix}_{target_id}")

            if st.button("Confirm Schedule", type="primary", key=f"btn_confirm_sched_{key_prefix}_{target_id}", use_container_width=True):
                    update_content_item_by_id(target_id, {
                        "title": updated_title,
                        "content": updated_content,
                        "status": "Scheduled",
                        "scheduled_for": f"{sched_date} at {sched_time.strftime('%H:%M')}"
                    })
                    st.toast("Content marked as Scheduled!", icon="⏰")
                    st.rerun()

    with act5:
        if st.button("🌐 Publish Now", type="primary", key=f"btn_publish_{key_prefix}_{target_id}", use_container_width=True):
            update_content_item_by_id(target_id, {
                "title": updated_title,
                "content": updated_content,
                "status": "Published"
            })
            st.toast("Published live!", icon="🚀")
            st.rerun()


# ============================================================
# 8. UNDER REVIEW PAGE RENDERER (CONNECTED TO CONTENT_ITEMS)
# ============================================================
def render_under_review():
    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>Content Under Review</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Audit, fact-check, and approve AI-generated drafts prior to staging and publication.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if "content_items" not in st.session_state:
        st.session_state["content_items"] = load_content_items()

    items = st.session_state["content_items"]
    pending_list = [d for d in items if d.get("status", "Draft") in ["Draft", "Under Review"]]
    revisions_list = [d for d in items if d.get("status") == "Revisions Requested"]
    approved_list = [d for d in items if d.get("status") == "Approved"]

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown(
            f"""
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                <span style="color: #E06427; font-size: 12px; font-weight: 700; text-transform: uppercase;">Pending Review</span>
                <h2 style="color: #0F172A; margin: 4px 0 0 0; font-size: 28px; font-weight: 800;">{len(pending_list)}</h2>
            </div>
            """, unsafe_allow_html=True
        )
    with m_col2:
        st.markdown(
            f"""
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                <span style="color: #2563EB; font-size: 12px; font-weight: 700; text-transform: uppercase;">Revisions Requested</span>
                <h2 style="color: #0F172A; margin: 4px 0 0 0; font-size: 28px; font-weight: 800;">{len(revisions_list)}</h2>
            </div>
            """, unsafe_allow_html=True
        )
    with m_col3:
        st.markdown(
            f"""
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                <span style="color: #16A34A; font-size: 12px; font-weight: 700; text-transform: uppercase;">Approved</span>
                <h2 style="color: #0F172A; margin: 4px 0 0 0; font-size: 28px; font-weight: 800;">{len(approved_list)}</h2>
            </div>
            """, unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    h1, h2, h3, h4, h5 = st.columns([1.5, 3, 2, 2, 1.5])
    with h1: st.markdown("<span style='font-size:12px; font-weight:700; color:#64748B;'>DRAFT ID</span>", unsafe_allow_html=True)
    with h2: st.markdown("<span style='font-size:12px; font-weight:700; color:#64748B;'>TITLE & FORMAT</span>", unsafe_allow_html=True)
    with h3: st.markdown("<span style='font-size:12px; font-weight:700; color:#64748B;'>TARGET AUDIENCE</span>", unsafe_allow_html=True)
    with h4: st.markdown("<span style='font-size:12px; font-weight:700; color:#64748B;'>SUBMITTED</span>", unsafe_allow_html=True)
    with h5: st.markdown("<span style='font-size:12px; font-weight:700; color:#64748B;'>ACTION</span>", unsafe_allow_html=True)

    st.markdown("<hr style='margin: 8px 0 16px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    if not pending_list:
        st.info("No drafts currently awaiting review.")
    else:
        for idx, item in enumerate(pending_list):
            short_id = str(item.get("id", f"REV-{idx + 1}"))[:8]
            r1, r2, r3, r4, r5 = st.columns([1.5, 3, 2, 2, 1.5])
            with r1:
                st.markdown(f"<span style='font-weight: 700; color: #0F172A; font-size: 13px;'>{short_id}</span>", unsafe_allow_html=True)
            with r2:
                st.markdown(f"<span style='font-weight: 600; color: #0F172A; font-size: 14px;'>{item.get('title', 'Untitled Draft')}</span><br><span style='color: #64748B; font-size: 12px;'>{item.get('format', 'Website Article')}</span>", unsafe_allow_html=True)
            with r3:
                st.markdown(f"<span style='background: #F1F5F9; border-radius: 4px; padding: 4px 8px; font-size: 12px; font-weight: 600; color: #334155;'>{item.get('audience', 'General Public')}</span>", unsafe_allow_html=True)
            with r4:
                st.markdown(f"<span style='color: #475569; font-size: 13px;'>{item.get('date', 'Today')}</span>", unsafe_allow_html=True)
            with r5:
                if st.button("Review", key=f"rev_item_{item.get('id', idx)}", type="primary", use_container_width=True):
                    st.session_state["active_review_id"] = item.get("id")

            st.markdown("<hr style='margin: 8px 0; border: none; border-top: 1px dashed #F1F5F9;'>", unsafe_allow_html=True)

    if "active_review_id" in st.session_state:
        selected = next((d for d in items if d.get("id") == st.session_state["active_review_id"]), None)
        if selected:
            st.markdown("<br>", unsafe_allow_html=True)
            head_col, close_col = st.columns([4, 1])
            with head_col:
                st.markdown(f"<h3 style='color: #0F172A; font-weight: 800;'>🔍 Audit Review: {selected.get('title')}</h3>", unsafe_allow_html=True)
                st.caption(f"Target: {selected.get('audience', 'N/A')} | Format: {selected.get('format', 'N/A')}")
            with close_col:
                if st.button("✖ Close", key="close_audit_view"):
                    del st.session_state["active_review_id"]
                    st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)
            audit_col1, audit_col2 = st.columns([3, 2], gap="large")

            with audit_col1:
                st.markdown("<h5 style='color: #1E293B; font-weight: 700;'>Generated Draft Content</h5>", unsafe_allow_html=True)
                content_text = selected.get("content", "No content text available.")
                st.markdown(
                    f"""
                    <div style="
                        background-color: #FFFFFF !important;
                        border: 1px solid #E2E8F0;
                        border-radius: 8px;
                        padding: 20px;
                        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                        font-size: 15px;
                        line-height: 1.6;
                        color: #1E293B !important;
                    ">
                        <p style="color: #1E293B !important; margin: 0;">{content_text.replace(chr(10), '<br>')}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with audit_col2:
                st.markdown("<h5 style='color: #1E293B; font-weight: 700;'>Source Grounding & Notes</h5>", unsafe_allow_html=True)
                with st.expander("🍃 Retrieved Grounding Passages (ChromaDB)", expanded=True):
                    sources = selected.get("sources", [])
                    if isinstance(sources, list) and len(sources) > 0:
                        for doc in sources:
                            st.info(getattr(doc, "page_content", str(doc)))
                    else:
                        st.caption("Matches source document context from local ChromaDB store.")

                st.markdown("<br>", unsafe_allow_html=True)

                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("✅ Approve for Publishing", type="primary", use_container_width=True):
                        selected["status"] = "Approved"
                        save_content_items(st.session_state["content_items"])
                        del st.session_state["active_review_id"]
                        st.toast("Draft approved for publication!", icon="✅")
                        st.rerun()
                with b2:
                    if st.button("📝 Request Revisions", use_container_width=True):
                        selected["status"] = "Revisions Requested"
                        save_content_items(st.session_state["content_items"])
                        del st.session_state["active_review_id"]
                        st.toast("Sent back for revisions.", icon="📝")
                        st.rerun()
                with b3:
                    if st.button("❌ Reject", use_container_width=True):
                        st.session_state["content_items"] = [d for d in items if d.get("id") != selected.get("id")]
                        save_content_items(st.session_state["content_items"])
                        del st.session_state["active_review_id"]
                        st.toast("Draft rejected and removed.", icon="🗑️")
                        st.rerun()


# ============================================================
# 9. APPROVED, PUBLISHED, KNOWLEDGE BASE & MEDIA VIEWS
# ============================================================
def render_approved():
    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>Approved Content</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Staging queue for verified content ready for live website publication or distribution.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    items = st.session_state.get("content_items", [])
    approved_items = [d for d in items if d.get("status") == "Approved"]
    scheduled_items = [d for d in items if d.get("status") == "Scheduled"]
    published_items = [d for d in items if d.get("status") == "Published"]

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown(f"<div style='background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px;'><span style='color:#059669;font-size:13px;font-weight:600;'>APPROVED</span><h2 style='color:#0F172A;margin:4px 0 0 0;'>{len(approved_items)}</h2></div>", unsafe_allow_html=True)
    with m_col2:
        st.markdown(f"<div style='background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px;'><span style='color:#2563EB;font-size:13px;font-weight:600;'>SCHEDULED</span><h2 style='color:#0F172A;margin:4px 0 0 0;'>{len(scheduled_items)}</h2></div>", unsafe_allow_html=True)
    with m_col3:
        st.markdown(f"<div style='background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px;'><span style='color:#64748B;font-size:13px;font-weight:600;'>PUBLISHED</span><h2 style='color:#0F172A;margin:4px 0 0 0;'>{len(published_items)}</h2></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if not approved_items:
        st.info("No approved items waiting in staging right now.")
        return

    for item in approved_items:
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            with c1:
                st.markdown(f"<h4 style='color:#0F172A;margin:0;'>{item.get('title', 'Untitled')}</h4>", unsafe_allow_html=True)
                st.caption(f"Format: {item.get('format', 'Website Article')} | Audience: {item.get('audience', 'General Public')}")
            with c2:
                if st.button("🌐 Publish Live", key=f"app_pub_{item.get('id')}", type="primary", use_container_width=True):
                    item["status"] = "Published"
                    save_content_items(st.session_state["content_items"])
                    st.toast("Published live!", icon="🚀")
                    st.rerun()


def render_published():
    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>Published Content Repository</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Archive and lifecycle view for published materials.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    items = st.session_state.get("content_items", [])
    published_items = [d for d in items if d.get("status") == "Published"]

    if not published_items:
        st.info("No published items yet.")
        return

    for item in published_items:
        with st.container(border=True):
            st.markdown(f"<h4 style='color:#0F172A;margin:0;'>{item.get('title', 'Untitled')}</h4>", unsafe_allow_html=True)
            st.caption(f"Format: {item.get('format', 'N/A')} | Date: {item.get('date', 'N/A')}")
            st.markdown(item.get("content", ""))


def render_knowledge_base():
    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>Document Knowledge Base</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Upload, audit, and manage official policy documents (PDF, DOCX, TXT) used for ChromaDB RAG grounding.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if "kb_documents" not in st.session_state:
        st.session_state.kb_documents = load_kb_metadata()

    total_docs = len(st.session_state.kb_documents)
    total_chunks = sum(doc.get("chunks", 0) for doc in st.session_state.kb_documents)

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown(f"<div style='background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px;'><span style='color:#64748B;font-size:12px;font-weight:700;'>INDEXED DOCUMENTS</span><h2 style='color:#0F172A;margin:4px 0 0 0;'>{total_docs}</h2></div>", unsafe_allow_html=True)
    with m_col2:
        st.markdown(f"<div style='background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px;'><span style='color:#008A90;font-size:12px;font-weight:700;'>EMBEDDED CHUNKS</span><h2 style='color:#0F172A;margin:4px 0 0 0;'>{total_chunks}</h2></div>", unsafe_allow_html=True)
    with m_col3:
        st.markdown(f"<div style='background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px;'><span style='color:#E06427;font-size:12px;font-weight:700;'>EMBEDDING MODEL</span><h3 style='color:#0F172A;margin:8px 0 0 0;font-size:18px;'>{EMBED_MODEL}</h3></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("<h3 style='color: #0F172A; font-size: 16px; font-weight: 700; margin-bottom: 4px;'>📥 Ingest Client Resources</h3>", unsafe_allow_html=True)
        uploaded_files = st.file_uploader("Upload files", type=["pdf", "docx", "txt"], accept_multiple_files=True, label_visibility="collapsed")

        _, up_col2 = st.columns([3, 1])
        with up_col2:
            if st.button("⚡ Process & Index Documents", type="primary", use_container_width=True):
                if uploaded_files:
                    with st.spinner("Embedding into ChromaDB..."):
                        per_file_counts = process_and_store_files(uploaded_files)
                        for f in uploaded_files:
                            # Replace existing entry if same file was re-uploaded
                            st.session_state.kb_documents = [
                                d for d in st.session_state.kb_documents if d.get("file") != f.name
                            ]
                            st.session_state.kb_documents.append({
                                "file": f.name,
                                "size": f"{round(f.size / 1024, 1)} KB",
                                "chunks": per_file_counts.get(f.name, 0),
                                "date": datetime.date.today().strftime("%Y-%m-%d"),
                                "status": "Active"
                            })
                        save_kb_metadata(st.session_state.kb_documents)
                        st.toast("Files indexed successfully into ChromaDB!", icon="✅")
                        st.rerun()
                else:
                    st.warning("Please select at least one PDF, DOCX, or TXT file first.")

    st.markdown("<br>", unsafe_allow_html=True)
    for idx, doc in enumerate(st.session_state.kb_documents):
        r1, r2, r3, r4 = st.columns([3, 1.5, 1.5, 1])
        with r1:
            st.markdown(f"<span style='color: #0F172A; font-weight: 600; font-size: 14px;'>📄 {doc['file']}</span>", unsafe_allow_html=True)
        with r2:
            st.markdown(f"<span style='color: #475569; font-size: 13px;'>{doc['chunks']} chunks</span>", unsafe_allow_html=True)
        with r3:
            st.markdown(f"<span style='color: #475569; font-size: 13px;'>{doc['date']}</span>", unsafe_allow_html=True)
        with r4:
            if st.button("🗑️", key=f"del_{doc['file']}_{idx}"):
                delete_doc_from_vector_store(doc["file"])
                st.session_state.kb_documents.pop(idx)
                save_kb_metadata(st.session_state.kb_documents)
                st.toast(f"Removed '{doc['file']}' from Knowledge Base and ChromaDB.", icon="🗑️")
                st.rerun()

def render_media_library():
    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>🖼️ Media Library</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Upload and manage images stored locally in <code>uploads/</code> for articles and website pages.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    os.makedirs(UPLOADS_DIR, exist_ok=True)

    with st.container(border=True):
        st.markdown("<h4 style='color: #0F172A; margin-bottom: 6px;'>📤 Upload New Media Assets</h4>", unsafe_allow_html=True)
        uploaded_assets = st.file_uploader(
            "Choose images",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="media_library_uploader"
        )
        if uploaded_assets:
            if st.button("💾 Save Uploaded Images", type="primary"):
                for img in uploaded_assets:
                    save_uploaded_image(img)
                st.toast(f"Saved {len(uploaded_assets)} image(s) to {UPLOADS_DIR}/!", icon="✅")
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    media_files = sorted([
        f for f in os.listdir(UPLOADS_DIR)
        if f.lower().endswith(valid_exts)
    ])

    if not media_files:
        st.info("No images uploaded yet. Upload PNG or JPG files above or attach cover images inside Content Hub.")
        return

    cols = st.columns(3)
    for idx, fname in enumerate(media_files):
        fpath = os.path.join(UPLOADS_DIR, fname)
        with cols[idx % 3]:
            with st.container(border=True):
                st.image(fpath, use_container_width=True)
                st.caption(f"**{fname}**")
                st.code(fpath, language=None)
                if st.button("🗑️ Delete", key=f"del_media_{fname}_{idx}", use_container_width=True):
                    os.remove(fpath)
                    st.toast(f"Deleted {fname}", icon="🗑️")
                    st.rerun()


def render_page_content_editor():
    st.markdown("<h2 style='color: #1E293B; font-weight: 800; margin-bottom: 0;'>📝 Website Page Manager</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 15px;'>Update text, headings, and descriptions for your live website pages (saved to <code>published_website.json</code>).</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if "page_contents" not in st.session_state:
        st.session_state.page_contents = load_page_contents()

    selected_page = st.selectbox("Select Page to Update", options=list(st.session_state.page_contents.keys()))
    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(f"#### Editing Content for: **{selected_page}**")
        current_blocks = st.session_state.page_contents[selected_page]
        updated_blocks = {}

        for block_key, block_value in current_blocks.items():
            if len(block_value) > 60:
                updated_blocks[block_key] = st.text_area(block_key, value=block_value, height=100, key=f"pg_{selected_page}_{block_key}")
            else:
                updated_blocks[block_key] = st.text_input(block_key, value=block_value, key=f"pg_{selected_page}_{block_key}")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("💾 Save & Sync to Website", type="primary"):
            st.session_state.page_contents[selected_page] = updated_blocks
            sync_published_website_data(page_contents=st.session_state.page_contents)
            st.toast(f"Changes for '{selected_page}' saved to published_website.json!", icon="✅")

    selected_page = st.selectbox("Select Page to Update", options=list(st.session_state.page_contents.keys()))
    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(f"#### Editing Content for: **{selected_page}**")
        current_blocks = st.session_state.page_contents[selected_page]
        updated_blocks = {}

        for block_key, block_value in current_blocks.items():
            if len(block_value) > 60:
                updated_blocks[block_key] = st.text_area(block_key, value=block_value, height=100)
            else:
                updated_blocks[block_key] = st.text_input(block_key, value=block_value)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("💾 Save Changes", type="primary"):
            st.session_state.page_contents[selected_page] = updated_blocks
            st.toast(f"Changes for '{selected_page}' saved successfully!", icon="✅")


def safe_render(func_names, fallback_title, fallback_desc):
    for name in func_names:
        if name in globals() and callable(globals()[name]):
            globals()[name]()
            return
    st.markdown(f"<h2 style='font-weight: 800; color: #1E293B;'>{fallback_title}</h2>", unsafe_allow_html=True)
    st.markdown(f"<p style='color: #64748B;'>{fallback_desc}</p>", unsafe_allow_html=True)
    st.info(f"{fallback_title} view is ready.")


# ============================================================
# 10. ROUTE HANDLERS (WIRED TO CONTENT_ITEMS)
# ============================================================
if "Dashboard" in nav_selection:
    header_col1, header_col2 = st.columns([3.5, 1.3])

    with header_col1:
        st.markdown("<h2 style='font-weight: 800; color: #1E293B; margin-bottom: 0;'>AI Content Management</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #64748B; font-size: 15px; margin-top: 4px;'>Create, review, edit, and publish content using approved TBIC information.</p>", unsafe_allow_html=True)

    with header_col2:
        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        if st.button("＋ Generate New Content", use_container_width=True, type="primary"):
            st.toast("Select 'AI Content Assistant' in the sidebar to generate a draft.")

    st.markdown("<br>", unsafe_allow_html=True)

    all_items = st.session_state.get("content_items", [])
    count_active = len([d for d in all_items if d.get("status", "Draft") not in ["Approved", "Scheduled", "Published"]])
    count_approved = len([d for d in all_items if d.get("status") == "Approved"])
    count_scheduled = len([d for d in all_items if d.get("status") == "Scheduled"])
    count_published = len([d for d in all_items if d.get("status") == "Published"])

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-number" style="color: #0F172A;">{count_active}</div>
                <div class="kpi-title">Active Workspace Items</div>
                <div class="kpi-sub">Drafts under review/editing</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-number" style="color: #0D9488;">{count_approved}</div>
                <div class="kpi-title">Approved</div>
                <div class="kpi-sub">Ready for distribution</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-number" style="color: #D97706;">{count_scheduled}</div>
                <div class="kpi-title">Scheduled</div>
                <div class="kpi-sub">Queued for post date</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-number" style="color: #0F172A;">{count_published}</div>
                <div class="kpi-title">Published</div>
                <div class="kpi-sub">Live on website</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown("<h4 style='font-weight: 700; color: #1E293B; margin-bottom: 16px;'>Unified Content Workflow</h4>", unsafe_allow_html=True)

    w1, w2, w3 = st.columns(3)
    with w1:
        st.markdown(
            """
            <div class="workflow-box" style="background-color: #E6F4F1;">
                <div class="wf-title" style="color: #0D9488;">1 · Generate Draft</div>
                <div class="wf-desc" style="color: #334155;">AI Content Assistant creates RAG-grounded draft</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with w2:
        st.markdown(
            """
            <div class="workflow-box" style="background-color: #FFF7ED;">
                <div class="wf-title" style="color: #C2410C;">2 · Content Hub & Editing Workspace</div>
                <div class="wf-desc" style="color: #334155;">Live text edit, media attachment, and vector grounding audit</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with w3:
        st.markdown(
            """
            <div class="workflow-box" style="background-color: #F1F5F9;">
                <div class="wf-title" style="color: #334155;">3 · Approve, Export, Schedule & Publish</div>
                <div class="wf-desc" style="color: #475569;">Approve content, download file, or publish live instantly</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown("<h4 style='font-weight: 700; color: #1E293B; margin-bottom: 20px;'>Recent Content Items</h4>", unsafe_allow_html=True)

    if not all_items:
        st.info("No content items generated yet. Use the **AI Content Assistant** to get started.")
    else:
        for item in all_items[-3:]:
            r_col1, r_col2 = st.columns([4, 1])
            with r_col1:
                st.markdown(f"<div style='font-weight: 700; color: #1E293B; font-size: 15px;'>{item.get('title', 'Untitled')}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='color: #64748B; font-size: 13px;'>Format: {item.get('format', 'General')}</div>", unsafe_allow_html=True)
            with r_col2:
                status = item.get("status", "Draft")
                pill_class = "pill-draft" if status in ["Under Review", "Draft", "Revisions Requested"] else "pill-approved"
                st.markdown(f"<div style='text-align: right;'><span class='status-pill {pill_class}'>{status}</span></div>", unsafe_allow_html=True)
            st.divider()

    st.markdown("</div>", unsafe_allow_html=True)

elif "AI Content Assistant" in nav_selection:
    render_ai_content_assistant()

elif "Content Hub" in nav_selection:
    render_content_hub()

elif "Published" in nav_selection:
    render_published()

elif "Knowledge Base" in nav_selection:
    render_knowledge_base()

elif "Media Library" in nav_selection:
    safe_render(["render_media_library"], "🖼 Media Library", "Manage image assets, logos, and publication files.")

elif "Website Page Manager" in nav_selection:
    render_page_content_editor()

elif "Social Scheduler" in nav_selection:
    safe_render(["render_social_scheduler"], "📅 Social Media Scheduler", "Schedule and monitor cross-platform social posts.")

elif "Site Modules" in nav_selection or "Campaigns" in nav_selection:
    safe_render(["render_site_modules"], "🚀 Site Modules & Campaigns", "Manage active campaigns and community modules.")

elif "Settings" in nav_selection or "RBAC" in nav_selection:
    safe_render(["render_settings_rbac", "render_settings"], "⚙️ Settings & Access Control", "Configure user roles and system settings.")

else:
    st.markdown(f"## {nav_selection.strip()}")
    st.info(f"Workspace view for {nav_selection.strip()} is active.")
