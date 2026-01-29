import argparse
from datetime import datetime

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama

PERSIST_DIR = "chroma_db"
COLLECTION = "novel_rag"

# Ollama models
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1:8b"

SYSTEM = """You are a careful novelist.
You MUST stay consistent with the retrieved canon (lore + previous chapters).
If canon conflicts, prefer the most recent chapter information.
Write in-scene with concrete actions, sensory detail, and dialogue.
Avoid meta commentary about being an AI. Do not mention "RAG" or "retrieval".
"""

USER_TEMPLATE = """You are writing the next chapter of a novel.

# Output requirements
- Length: 1200–1800 words
- Start with: "Chapter {chapter_num}: <Title>"
- Keep continuity: names, relationships, timeline, world rules
- Introduce at most 1 new named character (optional)
- End with a small hook (not a cliffhanger that breaks tone)

# What should happen next (author plan)
{plan}

# Retrieved canon (DO NOT contradict)
{context}

Now write Chapter {chapter_num}.
"""

def format_context(docs):
    blocks = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        txt = d.page_content.strip()
        blocks.append(f"[Source: {src}]\n{txt}")
    return "\n\n---\n\n".join(blocks)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter_num", type=int, required=True)
    ap.add_argument("--plan", type=str, required=True, help="What happens next?")
    ap.add_argument("--k", type=int, default=10, help="How many chunks to retrieve")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION,
    )

    # Retrieve relevant lore/chapter chunks
    docs = db.similarity_search(args.plan, k=args.k)
    context = format_context(docs)

    llm = ChatOllama(
        model=CHAT_MODEL,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    prompt = USER_TEMPLATE.format(
        chapter_num=args.chapter_num,
        plan=args.plan,
        context=context,
    )

    # ChatOllama expects a list of messages with roles
    resp = llm.invoke(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
    )

    # Print + save to file
    text = resp.content
    print(text)

    out_name = f"chapter_{args.chapter_num:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(out_name, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\n Saved: {out_name}")

if __name__ == "__main__":
    main()