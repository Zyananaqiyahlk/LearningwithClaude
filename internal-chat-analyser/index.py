import json, os, argparse, hashlib
from pathlib import Path
from datetime import datetime
import chromadb
from chromadb.utils import embedding_functions

def make_id(*parts):
    """Generate a guaranteed-unique ID by hashing all parts. Never produces duplicates."""
    raw = "_".join(str(p) for p in parts)
    return hashlib.md5(raw.encode()).hexdigest()

def chunk_text(text, size, overlap):
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start+size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

parser = argparse.ArgumentParser()
parser.add_argument("--chats", default="data/notes/conversations.json")
parser.add_argument("--docs",  default="data/notes/")
parser.add_argument("--chunk-size", type=int, default=600)
parser.add_argument("--overlap",    type=int, default=100)
parser.add_argument("--reset",      action="store_true")
args = parser.parse_args()

DB_PATH = "./data/chroma_db"
os.makedirs(DB_PATH, exist_ok=True)
db = chromadb.PersistentClient(path=DB_PATH)
ef = embedding_functions.DefaultEmbeddingFunction()

if args.reset:
    print("Resetting index...")
    try:
        db.delete_collection("my_knowledge")
    except Exception:
        pass

collection = db.get_or_create_collection(
    name="my_knowledge",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"}
)
print(f"Existing documents in index: {collection.count()}")

def load_claude_chats(path):
    if not Path(path).exists():
        print(f"  No conversations.json found at {path}")
        return [], [], []
    with open(path, encoding="utf-8") as f:
        convos = json.load(f)
    print(f"  Found {len(convos)} conversations")
    docs, ids, metas = [], [], []
    skipped = 0
    for ci, convo in enumerate(convos):
        title    = convo.get("name", "Untitled")
        raw_date = convo.get("created_at", "")
        date     = raw_date[:10] if raw_date else "unknown"
        try:
            dt    = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            month = dt.strftime("%B %Y")
        except Exception:
            month = "unknown"
        for mi, msg in enumerate(convo.get("chat_messages", [])):
            sender   = msg.get("sender", "unknown")
            text     = msg.get("text", "").strip()
            msg_date = msg.get("created_at", raw_date)[:10]
            if len(text) < 80:
                skipped += 1
                continue
            full_text = f"[{msg_date}] [{title}] [{sender}]:\n{text}"
            for xi, chunk in enumerate(chunk_text(full_text, args.chunk_size, args.overlap)):
                docs.append(chunk)
                ids.append(make_id("chat", ci, mi, xi))
                metas.append({
                    "source": "claude_chat",
                    "date":   msg_date or "unknown",
                    "month":  month or "unknown",
                    "title":  (title or "Untitled")[:100],
                    "role":   sender or "unknown",
                    "type":   "chat"
                })
    print(f"  Extracted {len(docs)} chunks ({skipped} skipped)")
    return docs, ids, metas

def load_documents(folder):
    if not Path(folder).exists():
        print(f"  No docs folder found at {folder}")
        return [], [], []
    files     = list(Path(folder).rglob("*"))
    supported = [f for f in files if f.suffix.lower() in (".txt", ".md", ".pdf")]
    print(f"  Found {len(supported)} documents in {folder}")
    docs, ids, metas = [], [], []
    for fi, file in enumerate(supported):
        text = ""
        if file.suffix.lower() == ".pdf":
            try:
                import PyPDF2
                with open(file, "rb") as f:
                    r = PyPDF2.PdfReader(f)
                    text = "\n".join(p.extract_text() for p in r.pages if p.extract_text())
            except Exception as e:
                print(f"    Skipping {file.name}: {e}")
                continue
        else:
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"    Skipping {file.name}: {e}")
                continue
        if not text.strip():
            continue
        full_text = f"[Document: {file.name}]\n{text.strip()}"
        sub = chunk_text(full_text, args.chunk_size, args.overlap)
        for xi, chunk in enumerate(sub):
            docs.append(chunk)
            ids.append(make_id("doc", fi, str(file.resolve()), xi))
            metas.append({
                "source":   "document",
                "filename": file.name or "unknown",
                "type":     "doc",
                "date":     "N/A",
                "month":    "N/A",
                "title":    (file.stem or "unknown")[:100],
                "role":     "document"
            })
        print(f"    {file.name} -> {len(sub)} chunks")
    return docs, ids, metas

def batch_upsert(collection, docs, ids, metas, batch_size=500):
    total = len(docs)
    if total == 0:
        return
    # Deduplicate before sending to ChromaDB
    seen, d2, i2, m2 = set(), [], [], []
    for d, i, m in zip(docs, ids, metas):
        if i not in seen:
            seen.add(i)
            d2.append(d); i2.append(i); m2.append(m)
    if len(d2) < total:
        print(f"  Removed {total - len(d2)} duplicates")
    total = len(d2)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        collection.upsert(documents=d2[start:end], ids=i2[start:end], metadatas=m2[start:end])
        print(f"  Indexed {end}/{total} chunks...")

if __name__ == "__main__":
    print("\n-- Indexing Claude chats --")
    cd, ci, cm = load_claude_chats(args.chats)
    print("\n-- Indexing documents --")
    dd, di, dm = load_documents(args.docs)
    all_docs  = cd + dd
    all_ids   = ci + di
    all_metas = cm + dm
    if not all_docs:
        print("\nNo content found.")
        exit(1)
    print(f"\n-- Embedding & storing {len(all_docs)} total chunks --")
    batch_upsert(collection, all_docs, all_ids, all_metas)
    print(f"\nDone. Index contains {collection.count()} chunks.")
    print("Run: streamlit run app.py")
