# Internal Chat Analyser

A RAG system that indexes your Claude conversation history and personal documents, then lets you chat with your own thinking history and generate PDF intelligence reports.

## What it does

- **Chat mode** — ask questions like "what topics have I explored most?" or "what did I work on in March?"
- **Report mode** — one-click PDF with: top topics, learning arc, key decisions, recurring problems, knowledge gaps, and next steps

## Setup

### 1 — Export your Claude chats
```
claude.ai → profile picture → Settings → Privacy → Export data
```
Download the ZIP, unzip it, find `conversations.json`.

### 2 — Install dependencies
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 3 — Set up your data folder
```bash
mkdir -p data/notes
cp /path/to/conversations.json data/notes/
# optionally drop .pdf, .md, .txt files into data/notes/
```

### 4 — Index (run once)
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python index.py --chats data/notes/conversations.json --docs data/notes/
```

### 5 — Run the app
```bash
streamlit run app.py
# Opens at http://localhost:8501
```

## Re-index after new chats
```bash
# Export fresh conversations.json, then:
python index.py --chats data/notes/conversations.json --reset
```

## Key design decisions

- **IDs use MD5 hashing** (`make_id()`) — prevents ChromaDB DuplicateIDError no matter what your files are named
- **Deduplication in batch_upsert** — safety net catches anything that slips through
- **ChromaDB on disk** — index survives restarts, no re-indexing needed
- **Local embeddings** — ChromaDB's DefaultEmbeddingFunction runs on your machine, no API cost for embedding
