# RAG Chatbot over Neo4j KB Graph

This project now includes a lightweight Graph-RAG chatbot that retrieves facts from Neo4j and answers chat questions.

## What was built

- `src/graph_rag_chatbot.py`
  - Connects to Neo4j KB graph (`User`-`INTERACT`->`Product`)
  - Retrieves graph context (global stats, user profile, product profile, recommendations)
  - Supports chat answers:
    - Without LLM key: deterministic answer from retrieved context
    - With `GROQ_API_KEY`: LLM answer grounded on retrieved JSON context

## Install

```bash
pip install -r requirements.txt
```

## Run chatbot

```bash
python src/graph_rag_chatbot.py
```

## Environment variables (optional)

- Neo4j:
  - `NEO4J_URI` (default: `bolt://localhost:7687`)
  - `NEO4J_USER` (default: `neo4j`)
  - `NEO4J_PASSWORD` (default: `12345678`)
- Groq:
  - `GROQ_API_KEY`
  - `GROQ_MODEL` (default: `llama-3.1-8b-instant`)

PowerShell example:

```powershell
$env:GROQ_API_KEY="your_key"
$env:GROQ_MODEL="llama-3.1-8b-instant"
python src/graph_rag_chatbot.py
```

## Example prompts

- `global stats`
- `recommend for user_1`
- `what did user_12 do recently?`
- `summary for product_20`
