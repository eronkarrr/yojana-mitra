"""data/ मधील PDF आणि TXT files वाचून search index तयार करतो."""
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 800   # अक्षरं (अंदाजे)
OVERLAP = 150


def read_file(path):
    """(page number, text) अशी यादी देतो."""
    if path.suffix.lower() == ".pdf":
        return [(i, p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages, 1)]
    return [(1, path.read_text(encoding="utf-8"))]


def chunk(text):
    """शब्दांच्या सीमेवर तुकडे पाडतो, म्हणजे शब्द मधे तुटत नाही."""
    words = text.split()
    chunks, current, length = [], [], 0
    for word in words:
        if current and length + len(word) + 1 > CHUNK_SIZE:
            chunks.append(" ".join(current))
            # शेवटचे सुमारे OVERLAP अक्षरांचे शब्द पुढच्या तुकड्यात घे
            keep, kept_len = [], 0
            for w in reversed(current):
                if kept_len + len(w) + 1 > OVERLAP:
                    break
                keep.insert(0, w)
                kept_len += len(w) + 1
            current, length = keep, kept_len
        current.append(word)
        length += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def main():
    docs, metas, ids = [], [], []
    for path in sorted(Path("data").glob("*")):
        if path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        for page, text in read_file(path):
            for n, piece in enumerate(chunk(text)):
                docs.append(piece)
                metas.append({"source": path.name, "page": page})
                ids.append(f"{path.name}-{page}-{n}")

    if not docs:
        raise SystemExit("data/ folder मध्ये text सापडला नाही.")

    model = SentenceTransformer("intfloat/multilingual-e5-small")
    vectors = model.encode([f"passage: {d}" for d in docs], normalize_embeddings=True)

    client = chromadb.PersistentClient(path="db")
    if "schemes" in [c.name for c in client.list_collections()]:
        client.delete_collection("schemes")
    collection = client.create_collection("schemes", metadata={"hnsw:space": "cosine"})
    collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=vectors.tolist())
    print(f"{len(docs)} chunks index झाले.")


if __name__ == "__main__":
    main()