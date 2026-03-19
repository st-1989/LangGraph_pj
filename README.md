# LangGraph RAG Agent

An agentic Retrieval-Augmented Generation (RAG) system built with [LangGraph](https://github.com/langchain-ai/langgraph).  
The agent iteratively retrieves context from local documents, judges whether the context is sufficient, optionally rewrites the query, and then synthesises a grounded answer.

---

## Repository structure

```
.
├── agent.py                       # RAG agent – AWS Bedrock backend
├── agentic_search_langgraph.py    # RAG agent – local Ollama backend
├── docs/                          # Knowledge-base documents (PDF / TXT / MD)
│   ├── A.pdf
│   ├── B.pdf
│   └── ...
└── chroma_db/                     # Persisted Chroma vector store (auto-generated)
```

---

## How it works

Both scripts implement the same LangGraph workflow:

```
START
  │
  ▼
retrieve  ──►  judge  ──► (sufficient or max rounds reached?)
                │                 │ YES
                │ NO              ▼
                └──►  rewrite   answer ──► END
                          │
                          └──► retrieve  (loop)
```

| Node | Description |
|------|-------------|
| **retrieve** | Runs a similarity search against the Chroma vector store and collects the top-6 chunks. |
| **judge** | Asks the LLM whether the retrieved context is sufficient to answer the question. |
| **rewrite** | Rewrites the query using the partial context to improve the next retrieval round. |
| **answer** | Synthesises the final answer from all accumulated context. |

A maximum of **2 retrieval rounds** are attempted before the agent falls back to answering with whatever context it has.

---

## Setup

### Prerequisites

- Python 3.10+
- Documents placed under `docs/` (`.pdf`, `.txt`, or `.md`)

### Install dependencies

```bash
pip install langgraph langchain langchain-community langchain-text-splitters chromadb unstructured pymupdf
```

### Backend-specific dependencies

**AWS Bedrock** (`agent.py`)
```bash
pip install langchain-aws boto3
```
Requires AWS credentials configured (e.g. `~/.aws/credentials` or environment variables `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).  
Default region: `us-east-1`.

| Resource | Model ID |
|----------|----------|
| LLM | `anthropic.claude-3-sonnet-20240229-v1:0` |
| Embeddings | `amazon.titan-embed-text-v1` |

**Local Ollama** (`agentic_search_langgraph.py`)
```bash
pip install langchain-ollama
```
Requires [Ollama](https://ollama.com/) running locally with the following models pulled:

```bash
ollama pull gpt-oss:20b          # LLM
ollama pull qwen3-embedding:8b   # Embedding model
```

---

## Usage

### AWS Bedrock agent

```bash
python agent.py
```

### Local Ollama agent

```bash
python agentic_search_langgraph.py
```

Both scripts start an interactive CLI loop:

```
Question> What is the main topic of document A?

=== Answer ===
...

=== Sources seen ===
- docs/A.pdf (page=1)
```

Type `exit` or `quit` to stop.

---

## Notes

- The first run builds and persists the Chroma vector store under `./chroma_db/`.  
  Subsequent runs reuse it unless the directory is deleted.
- Documents in `docs/` are chunked with a **chunk size of 1,000** characters and an **overlap of 200** characters.
- The retriever returns the top **6** most similar chunks per query.
