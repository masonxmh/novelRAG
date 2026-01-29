import os
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = Path("data")
PERSIST_DIR = "chroma_db"

# Choose your local embedding model in Ollama
EMBED_MODEL = "nomic-embed-text"  # good default

def load_markdown_docs(data_dir: Path):
    if not data_dir.exists():
        raise FileNotFoundError(f"Missing data folder: {data_dir.resolve()}")

    loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    return loader.load()

def main():
    docs = load_markdown_docs(DATA_DIR)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Rebuild index each time for simplicity.
    # If you want incremental updates, we can add doc IDs + upserts.
    if os.path.exists(PERSIST_DIR):
        # Chroma will reuse existing; to hard reset delete folder manually
        pass

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name="novel_rag",
    )
    db.persist()

    print(f"Indexed {len(chunks)} chunks into {PERSIST_DIR} (collection=novel_rag)")
    print(f"Embeddings model: {EMBED_MODEL}")

if __name__ == "__main__":
    main()