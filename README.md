# PDF RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) project. It accepts a text-based PDF as a knowledge source, extracts and chunks its text, creates embeddings, retrieves relevant chunks using cosine similarity, and optionally generates a grounded answer with the OpenAI API.

## Architecture

PDF → text extraction → chunking → embeddings → vector knowledge base → query embedding → cosine similarity → top-k chunks → prompt augmentation → answer.

## Project structure

```text
pdf-rag-pipeline/
├── RAG_Pipeline.ipynb
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── .gitkeep
└── knowledge_base/
    └── .gitkeep
```

## 1. Setup

Python 3.10 or newer is recommended.

```bash
git clone <your-repository-url>
cd pdf-rag-pipeline

python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

The first run downloads `all-MiniLM-L6-v2` from Hugging Face.

## 2. Add a PDF

Place a selectable-text PDF inside `data/`, for example:

```text
data/my_document.pdf
```

Scanned/image-only PDFs need OCR before this pipeline can extract their text.

## 3. Run the Python application

```bash
python main.py --pdf data/my_document.pdf
```

Optional parameters:
```bash
python main.py --pdf data/my_document.pdf --top-k 5 --chunk-size 800 --overlap 150
```

Ask questions in the terminal. Enter `exit` to stop. The vector knowledge base is saved under `knowledge_base/`.

## 4. Enable generated answers (optional)

Without an API key, the application still performs retrieval and prints the evidence passages. To generate natural-language answers, set an OpenAI API key.

Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="your_api_key"
```

macOS/Linux:
```bash
export OPENAI_API_KEY="your_api_key"
```

Then run `main.py` again. You can optionally set `OPENAI_MODEL`; the default is `gpt-4o-mini`. Never commit API keys to Git.

## 5. Run the notebook

```bash
jupyter notebook
```

Open `RAG_Pipeline.ipynb`, update the `PDF_PATH` variable to your PDF, and run the cells from top to bottom. The notebook walks through extraction, chunking, embeddings, cosine similarity, retrieval, prompt construction, and optional generation.

## How cosine similarity is used

For query vector \(q\) and chunk vector \(d\):

\[
\operatorname{cosine}(q,d)=\frac{q\cdot d}{\|q\|\|d\|}
\]

A score closer to 1 indicates a more similar direction between the vectors. The code ranks chunks by descending cosine similarity and returns the top-k passages.

## Notes and limitations

- The default chunking is character-based and preserves page numbers. For production, consider token-aware or sentence-aware chunking.
- This starter project stores vectors locally as NumPy arrays. It is suitable for a small PDF; a vector database can be added later.
- Similarity is a retrieval signal, not proof that a passage answers the question.
- PDF extraction quality depends on the PDF. Tables, columns, and scanned pages may need extra processing.
- The notebook and CLI share the same core implementation in `main.py`, reducing duplicated logic.

## Suggested Git workflow

```bash
git init
git add .
git commit -m "Build end-to-end PDF RAG pipeline"
git branch -M main
git remote add origin <your-repository-url>
git push -u origin main
```
