from __future__ import annotations

from typing import Annotated, Literal, TypedDict
from operator import add
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings


# -----------------------------
# 1. Local models (Ollama)
# -----------------------------
llm = ChatOllama(
    model="gpt-oss:20b",
    temperature=0,
    validate_model_on_init=True,
)

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:8b",
    validate_model_on_init=True,
)

# -----------------------------
# 2. Load documents
# -----------------------------
def load_documents(doc_dir: str = "docs"):
    all_docs = []

    txt_loader = DirectoryLoader(
        doc_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        silent_errors=True,
        show_progress=True,
    )
    md_loader = DirectoryLoader(
        doc_dir,
        glob="**/*.md",
        loader_cls=UnstructuredMarkdownLoader,
        silent_errors=True,
        show_progress=True,
    )
    pdf_loader = DirectoryLoader(
        doc_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        silent_errors=True,
        show_progress=True,
    )

    for loader in [txt_loader, md_loader, pdf_loader]:
        try:
            all_docs.extend(loader.load())
        except Exception as e:
            print(f"[warn] loader failed: {e}")

    if not all_docs:
        raise ValueError("No documents found under ./docs")

    return all_docs


# -----------------------------
# 3. Build / load vector store
# -----------------------------
def build_vectorstore(persist_dir: str = "./chroma_db"):
    raw_docs = load_documents("docs")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    split_docs = splitter.split_documents(raw_docs)

    vectordb = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    return vectordb


vectordb = build_vectorstore()
retriever = vectordb.as_retriever(search_kwargs={"k": 6})


# -----------------------------
# 4. LangGraph state
# -----------------------------
class AgentState(TypedDict):
    query: str
    retrieved_texts: Annotated[list[str], add]
    retrieved_sources: Annotated[list[str], add]
    search_round: int
    sufficient: bool
    answer: str


# -----------------------------
# 5. Nodes
# -----------------------------
def retrieve_node(state: AgentState):
    docs = retriever.invoke(state["query"])

    texts = []
    sources = []

    for d in docs:
        texts.append(d.page_content)
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", None)
        if page is not None:
            sources.append(f"{src} (page={page})")
        else:
            sources.append(str(src))

    return {
        "retrieved_texts": texts,
        "retrieved_sources": sources,
        "search_round": state["search_round"] + 1,
    }


def judge_node(state: AgentState):
    context = "\n\n".join(state["retrieved_texts"][:6])

    prompt = f"""
You are judging whether the retrieved context is sufficient.

Question:
{state["query"]}

Retrieved context:
{context}

Return exactly one word:
YES
or
NO
"""

    result = llm.invoke(prompt).content.strip().upper()
    sufficient = result.startswith("YES")
    return {"sufficient": sufficient}


def route_after_judge(state: AgentState) -> Literal["answer", "rewrite"]:
    if state["sufficient"]:
        return "answer"
    if state["search_round"] >= 2:
        return "answer"
    return "rewrite"


def rewrite_query_node(state: AgentState):
    context = "\n\n".join(state["retrieved_texts"][:4])

    prompt = f"""
Rewrite the user's question into a better retrieval query.

Original question:
{state["query"]}

Previously retrieved context:
{context}

Return only the rewritten search query in one line.
"""

    new_query = llm.invoke(prompt).content.strip()
    if not new_query:
        new_query = state["query"]

    return {"query": new_query}


def answer_node(state: AgentState):
    context = "\n\n".join(state["retrieved_texts"])
    sources = "\n".join(f"- {s}" for s in state["retrieved_sources"])

    prompt = f"""
Answer the question using only the retrieved context.
If the context is insufficient, say clearly what is missing.

Question:
{state["query"]}

Context:
{context}

Sources:
{sources}

Requirements:
- Be precise.
- Quote source file names where useful.
- Do not fabricate facts not supported by the context.
"""

    answer = llm.invoke(prompt).content.strip()
    return {"answer": answer}


# -----------------------------
# 6. Build graph
# -----------------------------
graph = StateGraph(AgentState)

graph.add_node("retrieve", retrieve_node)
graph.add_node("judge", judge_node)
graph.add_node("rewrite", rewrite_query_node)
graph.add_node("answer", answer_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "judge")
graph.add_conditional_edges("judge", route_after_judge)
graph.add_edge("rewrite", "retrieve")
graph.add_edge("answer", END)

app = graph.compile()


# -----------------------------
# 7. CLI
# -----------------------------
if __name__ == "__main__":
    while True:
        q = input("\nQuestion> ").strip()
        if q.lower() in {"exit", "quit"}:
            break

        result = app.invoke(
            {
                "query": q,
                "retrieved_texts": [],
                "retrieved_sources": [],
                "search_round": 0,
                "sufficient": False,
                "answer": "",
            }
        )

        print("\n=== Answer ===")
        print(result["answer"])

        print("\n=== Sources seen ===")
        for s in result["retrieved_sources"]:
            print("-", s)