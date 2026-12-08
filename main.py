"""
PDF RAG Pipeline
- Loads a text-based PDF
- Splits extracted text into overlapping chunks
- Creates sentence-transformer embeddings
- Retrieves relevant chunks using cosine similarity
- Optionally generates a grounded answer with OpenAI

Run:
    python main.py --pdf data/your_document.pdf
    python main.py --pdf data/your_document.pdf --top-k 4

Set OPENAI_API_KEY to enable answer generation. Without it, the app displays
the retrieved passages so retrieval can still be tested end-to-end.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_KB_DIR = PROJECT_DIR / "knowledge_base"


def extract_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract text page-by-page, retaining page numbers as metadata."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_number, "text": text})
    if not pages:
        raise ValueError(
            "No selectable text was found. This may be a scanned PDF; "
            "run OCR first, then use the OCR-processed PDF."
        )
    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Create character-based chunks without mixing page metadata."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": len(chunks),
                    "page": page["page"],
                    "text": chunk_text,
                })
            if end == len(text):
                break
            start = end - overlap
    return chunks


class PDFKnowledgeBase:
    """In-memory vector knowledge base with JSON/NPY persistence."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

    def build(self, pdf_path: str | Path, chunk_size: int = 800,
              overlap: int = 150) -> int:
        pages = extract_pdf(pdf_path)
        self.chunks = chunk_pages(pages, chunk_size, overlap)
        texts = [item["text"] for item in self.chunks]
        self.embeddings = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True,
            normalize_embeddings=True
        )
        return len(self.chunks)

    def save(self, directory: str | Path = DEFAULT_KB_DIR) -> None:
        if self.embeddings is None:
            raise RuntimeError("Build or load the knowledge base first.")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "metadata.json").write_text(
            json.dumps({"model_name": self.model_name}, indent=2),
            encoding="utf-8"
        )

    def load(self, directory: str | Path = DEFAULT_KB_DIR) -> None:
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.model_name = metadata["model_name"]
        self.model = SentenceTransformer(self.model_name)
        self.chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        self.embeddings = np.load(directory / "embeddings.npy")

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if self.embeddings is None or not self.chunks:
            raise RuntimeError("Knowledge base is empty. Build or load it first.")
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        query_vector = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        scores = cosine_similarity(query_vector, self.embeddings)[0]
        best_indices = np.argsort(scores)[::-1][:max(1, top_k)]

        results = []
        for index in best_indices:
            item = dict(self.chunks[int(index)])
            item["score"] = float(scores[index])
            results.append(item)
        return results


def generate_answer(query: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """Use OpenAI if configured; otherwise return retrieved context transparently."""
    context = "\n\n".join(
        f"[Page {item['page']} | similarity {item['score']:.3f}]\n{item['text']}"
        for item in retrieved_chunks
    )
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "OPENAI_API_KEY is not set, so generation is skipped. "
            "Here are the retrieved passages to use as evidence:\n\n" + context
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the optional OpenAI package: pip install openai") from exc

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied PDF context. "
                    "If the context does not contain the answer, say you cannot find "
                    "the answer in this document. Cite page numbers in your answer."
                ),
            },
            {
                "role": "user",
                "content": f"PDF context:\n{context}\n\nQuestion: {query}",
            },
        ],
    )
    return response.choices[0].message.content or "No answer was generated."


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about any text-based PDF.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF knowledge source")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()

    kb = PDFKnowledgeBase()
    count = kb.build(args.pdf, args.chunk_size, args.overlap)
    kb.save()
    print(f"\nKnowledge base created: {count} chunks saved in {DEFAULT_KB_DIR}")

    print("\nAsk questions about your PDF. Type 'exit' to stop.")
    while True:
        query = input("\nYour question: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        retrieved = kb.retrieve(query, top_k=args.top_k)
        print("\n--- Retrieved chunks ---")
        for item in retrieved:
            print(f"\n[Page {item['page']} | cosine similarity: {item['score']:.4f}]")
            print(item["text"])
        print("\n--- Answer ---")
        print(generate_answer(query, retrieved))


if __name__ == "__main__":
    main()
