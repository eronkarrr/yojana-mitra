"""प्रश्नाशी जुळणारे 3 भाग दाखवतो आणि result.txt मध्येही लिहितो."""
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Windows terminal मध्ये मराठी print करताना encoding चुकू नये म्हणून
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

model = SentenceTransformer("intfloat/multilingual-e5-small")
collection = chromadb.PersistentClient(path="db").get_collection("schemes")

while True:
    question = input("\nप्रश्न (बंद करायला Enter): ").strip()
    if not question:
        break
    vector = model.encode([f"query: {question}"], normalize_embeddings=True)
    result = collection.query(query_embeddings=vector.tolist(), n_results=3)

    lines = [f"प्रश्न: {question}"]
    for doc, meta in zip(result["documents"][0], result["metadatas"][0]):
        lines.append(f"\n--- {meta['source']}, page {meta['page']} ---\n{doc}")
    output = "\n".join(lines)

    # terminal मध्ये मराठी तुटक दिसलं तरी result.txt (VS Code मध्ये) नीट दिसेल
    Path("result.txt").write_text(output, encoding="utf-8")
    print(output)
    print("\n>>> हाच output result.txt मध्ये लिहिला आहे. VS Code मध्ये उघडून वाच. <<<")