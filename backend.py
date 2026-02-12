import os
import shutil
from pathlib import Path
from dotenv import load_dotenv


DATA_DIR = Path("data")
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"

load_dotenv(override=False)

CHAT_MODEL = os.getenv("CHAT_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")


def require_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY")


def save_uploads_to_dir(uploaded_files, dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for uf in uploaded_files:
        out_path = dest_dir / uf.name
        out_path.write_bytes(uf.getbuffer())
        saved.append(out_path)
    return saved


def load_pdfs(pdf_paths: list[Path]):
    import os
    from contextlib import redirect_stderr
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except Exception:  
        from langchain.document_loaders import PyPDFLoader

    docs = []
    errors = []
    for p in pdf_paths:
        loaded_docs = None
        try:
            with open(os.devnull, 'w', encoding='utf-8') as devnull:
                with redirect_stderr(devnull):
                    loader = PyPDFLoader(str(p))
                    loaded_docs = loader.load()
            
            if loaded_docs and len(loaded_docs) > 0:
                docs.extend(loaded_docs)
            else:
                errors.append((p.name, "PDF loaded but contains no readable content"))
        except Exception as e:
            errors.append((p.name, f"{type(e).__name__}: {str(e)}"))
    return docs, errors


def split_docs(docs, chunk_size: int, chunk_overlap: int):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except Exception:
        from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(splits, embedding_model: str):
    import time
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)

    try:
        from langchain_community.vectorstores import Chroma
    except Exception:  
        from langchain.vectorstores import Chroma  

    collection_name = "pdf_rag"
    
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
    except Exception:
        pass
    
    if CHROMA_DIR.exists():
        max_retries = 3
        for attempt in range(max_retries):
            try:
                for child in CHROMA_DIR.iterdir():
                    try:
                        if child.is_dir():
                            shutil.rmtree(child, ignore_errors=True)
                        else:
                            if attempt > 0:
                                time.sleep(0.5)
                            child.unlink(missing_ok=True)
                    except PermissionError:
                        if attempt < max_retries - 1:
                            time.sleep(0.5)
                            continue
                        pass
                break
            except PermissionError:
                if attempt < max_retries - 1:
                    time.sleep(0.5)
                    continue
                pass

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    
    return Chroma.from_documents(
        splits,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=collection_name,
    )


def answer_question(llm_model: str, vectorstore, question: str, chat_history: list[dict], k: int):
    from langchain_google_genai import ChatGoogleGenerativeAI

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    try:
        docs = retriever.invoke(question)
    except AttributeError:
        docs = retriever.get_relevant_documents(question)

    context = "\n\n".join(
        f"[Source {i+1}] {d.page_content}" for i, d in enumerate(docs)
    )

    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_history[-8:]
    )

    prompt = f"""You are a helpful assistant that answers questions about uploaded PDFs.
Use ONLY the provided context. If the answer is not in the context, say you don't know.

Chat history:
{history_text}

Context:
{context}

Question:
{question}

Answer (be concise, cite sources like [Source 1], [Source 2] when relevant):
"""

    llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0.2)
    resp = llm.invoke(prompt)

    answer = getattr(resp, "content", str(resp))
    sources = [
        {
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
        }
        for d in docs
    ]
    return answer, sources
