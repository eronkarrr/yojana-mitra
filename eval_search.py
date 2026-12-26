"""questions.txt मधले सगळे प्रश्न (प्रत्येक ओळीला एक) एकदम चालवतो.
निकाल report.txt मध्ये लिहितो. distance जितकं कमी, तितका तुकडा प्रश्नाच्या जवळ."""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

questions = [q.strip() for q in Path("questions.txt").read_text(encoding="utf-8").splitlines() if q.strip()]
if not questions:
    raise SystemExit("questions.txt रिकामी आहे. प्रत्येक ओळीला एक प्रश्न लिही.")

model = SentenceTransformer("intfloat/multilingual-e5-small")
collection = chromadb.PersistentClient(path="db").get_collection("schemes")

lines = []
for number, question in enumerate(questions, 1):
    vector = model.encode([f"query: {question}"], normalize_embeddings=True)
    result = collection.query(query_embeddings=vector.tolist(), n_results=3)
    lines.append(f"==== {number}. {question}")
    for rank, (doc, meta, dist) in enumerate(
        zip(result["documents"][0], result["metadatas"][0], result["distances"][0]), 1
    ):
        preview = doc[:300].replace("\n", " ")
        lines.append(f"[{rank}] distance={dist:.3f}  {meta['source']}, page {meta['page']}")
        lines.append(f"    {preview}")
    lines.append("")

Path("report.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"{len(questions)} प्रश्न तपासले. report.txt VS Code मध्ये उघडून वाच.")
