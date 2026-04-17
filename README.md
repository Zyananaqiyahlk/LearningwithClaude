# LearningwithClaude

A collection of projects, skills, and tools built while learning with Claude.

Each folder is a standalone project — RAG apps, MCP integrations, AI agents, Streamlit tools, and more.

## Projects

| Project | Description |
|---|---|
| `internal-chat-analyser` | RAG system that indexes your Claude conversation history + personal docs into ChromaDB, with a Streamlit chat UI and auto-generated PDF intelligence reports |

## Stack

Python · Streamlit · ChromaDB · Anthropic SDK · reportlab · MCP · GitNexus

## How to use each project

Every project folder contains:
- `index.py` — data ingestion + indexing (run once)
- `app.py` — Streamlit UI
- `requirements.txt` — dependencies
- `README.md` — project-specific setup instructions

```bash
cd <project-folder>
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."
python index.py   # index your data
streamlit run app.py   # launch the app
```
