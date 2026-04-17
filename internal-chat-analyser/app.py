import streamlit as st
import anthropic
import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime
from pathlib import Path
from report import generate_report

st.set_page_config(page_title="Internal Chat Analyser", page_icon="🧠", layout="wide")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');
  .block-container { padding-top: 1.5rem; }
  .app-title { font-family:'DM Mono',monospace; font-size:26px; font-weight:500; letter-spacing:-0.5px; margin:0 0 2px; }
  .app-sub   { font-family:'DM Sans',sans-serif; font-size:13px; color:#888; margin:0 0 1.5rem; }
  #MainMenu { visibility:hidden; } footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_db():
    db_path = "./data/chroma_db"
    if not Path(db_path).exists():
        return None, None
    ef = embedding_functions.DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=db_path)
    try:
        col = client.get_collection(name="my_knowledge", embedding_function=ef)
        return client, col
    except Exception:
        return client, None

@st.cache_resource
def load_claude():
    return anthropic.Anthropic()

db_client, collection = load_db()
claude = load_claude()

for key, val in {
    "chat_history": [], "report_data": None,
    "report_pdf": None, "active_tab": "chat",
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

def search(query, top_k=6, filters=None):
    if collection is None:
        return []
    kwargs = {
        "query_texts": [query],
        "n_results": min(top_k, max(1, collection.count())),
        "include": ["documents", "metadatas", "distances"]
    }
    if filters:
        kwargs["where"] = filters
    try:
        results = collection.query(**kwargs)
    except Exception as e:
        st.error(f"Search error: {e}")
        return []
    chunks = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        chunks.append({
            "text": doc, "score": round(1 - dist / 2, 3),
            "date": meta.get("date", ""), "month": meta.get("month", ""),
            "title": meta.get("title", ""), "role": meta.get("role", ""),
            "source": meta.get("source", ""), "type": meta.get("type", "")
        })
    return chunks

def ask_claude_chat(question, chunks, history):
    context = "\n\n---\n\n".join(
        f"[{c['date']}] [{c['title']}] [{c['role']}]:\n{c['text']}" for c in chunks
    )
    system = f"""You are a personal intelligence analyst with access to this person's
Claude conversation history and personal documents.
Help them understand their own thinking, learning patterns, and decisions.
Reference specific conversations by date and title when possible.
If the answer isn't in the context, say so clearly.

RETRIEVED CONTEXT:
{context}

Today: {datetime.now().strftime('%B %d, %Y')}"""
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-10:] if m["role"] in ("user", "assistant")
    ]
    messages.append({"role": "user", "content": question})
    response = claude.messages.create(
        model="claude-sonnet-4-6", max_tokens=1500,
        system=system, messages=messages
    )
    return response.content[0].text

def generate_analysis():
    sections = {
        "top_topics": {"query": "most common topics questions asked frequently",
            "prompt": "Identify the top 8-10 topics this person asks about most. For each: name it, estimate frequency, note their focus. Bullets."},
        "learning_arc": {"query": "learning progress development growth over time",
            "prompt": "Describe how this person's knowledge evolved over time. Be specific about time periods. What deepened? What shifted?"},
        "key_decisions": {"query": "decided chose picked selected decision choice",
            "prompt": "Identify major technical or strategic decisions. For each: what was decided, options considered, reasoning used. Numbered list."},
        "recurring_problems": {"query": "problem error issue bug stuck confused struggling",
            "prompt": "What problems come up repeatedly? What keeps being a sticking point? Any still unresolved? Be direct."},
        "knowledge_gaps": {"query": "understand confused unsure don't know learn more",
            "prompt": "What are the most significant knowledge gaps? Topics started but not followed through? Bullets."},
        "next_steps": {"query": "next steps future goals plan build create improve",
            "prompt": "Give 5-7 specific prioritised recommendations based on their actual history. No generic advice."},
    }
    analysis = {}
    progress = st.progress(0)
    status = st.empty()
    for i, (key, cfg) in enumerate(sections.items()):
        status.text(f"Analysing: {key.replace('_', ' ').title()}...")
        progress.progress((i + 1) / len(sections))
        chunks = search(cfg["query"], top_k=8)
        if not chunks:
            analysis[key] = "Insufficient data."
            continue
        context = "\n\n---\n\n".join(f"[{c['date']}] [{c['title']}]:\n{c['text']}" for c in chunks)
        response = claude.messages.create(
            model="claude-sonnet-4-6", max_tokens=800,
            messages=[{"role": "user", "content": f"{cfg['prompt']}\n\nCONTEXT:\n{context}"}]
        )
        analysis[key] = response.content[0].text
    progress.empty()
    status.empty()
    return analysis

with st.sidebar:
    st.markdown("### 🧠 Chat Analyser")
    if collection is not None:
        st.metric("Indexed chunks", f"{collection.count():,}")
    else:
        st.error("No index found.\nRun: `python index.py`")
        st.stop()
    with st.expander("🔍 Filters"):
        role_filter = st.selectbox("Role", ["All", "My questions only (human)", "Claude answers only (assistant)", "Documents only"])
        top_k = st.slider("Chunks to retrieve", 3, 12, 6)
        show_sources = st.checkbox("Show source chunks", value=True)
    st.markdown("---")
    if st.button("💬 Chat with your history", use_container_width=True):
        st.session_state.active_tab = "chat"
    if st.button("📊 Generate PDF report", use_container_width=True):
        st.session_state.active_tab = "report"
    if st.session_state.chat_history:
        st.markdown("---")
        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

st.markdown('<div class="app-title">Internal Chat Analyser</div>', unsafe_allow_html=True)
st.markdown('<div class="app-sub">Your conversation history · your thinking · your patterns</div>', unsafe_allow_html=True)

where_clause = None
if role_filter == "My questions only (human)": where_clause = {"role": "human"}
elif role_filter == "Claude answers only (assistant)": where_clause = {"role": "assistant"}
elif role_filter == "Documents only": where_clause = {"source": "document"}

if st.session_state.active_tab == "chat":
    if not st.session_state.chat_history:
        st.markdown("**Try asking:**")
        cols = st.columns(2)
        starters = ["What topics have I explored most?", "How has my learning evolved over time?",
                    "What decisions have I made and why?", "What problems keep coming up for me?",
                    "What should I focus on next?", "What did I work on in the last month?"]
        for i, q in enumerate(starters):
            if cols[i % 2].button(q, key=f"s{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": q})
                st.rerun()
        st.markdown("---")

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="🧑"):
                st.write(msg["content"])
        elif msg["role"] == "assistant":
            with st.chat_message("assistant", avatar="🧠"):
                st.write(msg["content"])
                if show_sources and msg.get("sources"):
                    with st.expander(f"📎 {len(msg['sources'])} sources"):
                        for i, c in enumerate(msg["sources"]):
                            st.markdown(f"**{i+1}.** `{c['date']}` · *{c['title'][:50]}* · score: `{c['score']}`")
                            st.code(c["text"][:300] + "...", language=None)

    question = st.chat_input("Ask anything about your Claude history...")
    if question:
        with st.chat_message("user", avatar="🧑"): st.write(question)
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("assistant", avatar="🧠"):
            with st.status("Searching...", expanded=False) as status:
                chunks = search(question, top_k=top_k, filters=where_clause)
                status.write(f"Found {len(chunks)} chunks")
                status.write("Asking Claude...")
                answer = ask_claude_chat(question, chunks, st.session_state.chat_history[:-1])
                status.update(label="Done", state="complete")
            st.write(answer)
            if show_sources and chunks:
                with st.expander(f"📎 {len(chunks)} sources"):
                    for i, c in enumerate(chunks):
                        st.markdown(f"**{i+1}.** `{c['date']}` · *{c['title'][:50]}* · score: `{c['score']}`")
                        st.code(c["text"][:300] + "...", language=None)
        st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": chunks})

elif st.session_state.active_tab == "report":
    st.markdown("### 📊 Generate your intelligence report")
    st.markdown("Claude analyses your entire history across 6 dimensions and generates a downloadable PDF.")
    total_chunks = collection.count()
    try:
        sample = collection.get(limit=min(total_chunks, 5000), include=["metadatas"])
        titles = set(m.get("title", "") for m in sample["metadatas"])
        chat_metas = [m for m in sample["metadatas"] if m.get("source") == "claude_chat"]
        dates = sorted(set(m.get("date", "") for m in chat_metas if m.get("date") not in ("unknown", "N/A")))
        date_range = f"{dates[0]} to {dates[-1]}" if len(dates) >= 2 else "N/A"
        total_conversations = len(titles)
    except Exception:
        total_conversations, date_range = "N/A", "N/A"
    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed chunks", f"{total_chunks:,}")
    col2.metric("Conversations", total_conversations)
    col3.metric("Date range", date_range)
    st.markdown("---")
    if st.button("🚀 Generate report", type="primary", use_container_width=True):
        with st.spinner("Analysing across 6 dimensions (~60s)..."):
            analysis = generate_analysis()
        st.session_state.report_data = analysis
        stats = {"total_conversations": total_conversations, "total_messages": total_chunks,
                 "date_range": date_range, "top_topic": analysis.get("top_topics", "")[:40] + "..."}
        st.session_state.report_pdf = generate_report(analysis, stats)
        st.success("PDF ready!")
    if st.session_state.report_data:
        st.markdown("---")
        st.markdown("### Preview")
        for key, label in [("top_topics","Top Topics"),("learning_arc","Learning Arc"),
                           ("key_decisions","Key Decisions"),("recurring_problems","Recurring Problems"),
                           ("knowledge_gaps","Knowledge Gaps"),("next_steps","Recommended Next Steps")]:
            content = st.session_state.report_data.get(key, "")
            if content:
                with st.expander(f"**{label}**"): st.markdown(content)
    if st.session_state.report_pdf:
        st.markdown("---")
        st.download_button(label="⬇️ Download PDF report", data=st.session_state.report_pdf,
            file_name=f"intelligence_report_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf", type="primary", use_container_width=True)
