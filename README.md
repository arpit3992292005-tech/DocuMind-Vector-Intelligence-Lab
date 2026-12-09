<img width="4213" height="6909" alt="diagram (1)" src="https://github.com/user-attachments/assets/c98d9b6a-99eb-4cfc-9d31-1266f0dafb7d" />
# DocuMind Research Lab

A Streamlit RAG application and vector-index benchmarking workbench. Users can upload PDF, TXT, MD, and DOCX files, build Flat / IVF / HNSW indexes, ask document-grounded questions, and benchmark retrieval.

## User experience

Users do **not** enter an API key. The app owner configures one Groq API key as a server-side secret. Never expose or commit that key.

## Run locally (macOS)

```bash
# 1. Enter this project folder
cd documind_research

# 2. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Upgrade installer tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Configure the owner's key locally
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml and replace the placeholder with your real Groq key.

# 6. Start the app
python -m streamlit run app.py
```

You can alternatively set `GROQ_API_KEY` as an environment variable. The app checks the environment first, then Streamlit secrets.

## Deploy on Streamlit Community Cloud

1. Push the contents of this project folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app and select `app.py` as the main file.
3. Open the app's **Settings → Secrets**.
4. Add the following TOML (replace the placeholder with your own key):

```toml
GROQ_API_KEY = "your-owner-api-key"
GROQ_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

5. Save and deploy/reboot the app.

Do not upload `.streamlit/secrets.toml`, `.env`, or any API key to GitHub. `.gitignore` excludes these files.

## Research metrics

- Recall@K currently measures overlap with Flat's exact top-K neighbours. It is **index agreement**, not human-labelled semantic relevance.
- Mean and p95 latency measure local vector-search time and exclude LLM generation.
- Build time measures index construction after embeddings are generated.
- Serialized index size is a reproducible proxy for index storage, not the complete process RAM footprint.

For a stronger academic evaluation, create a labelled query set with known relevant chunks and report human-labelled Recall@K separately. Benchmark results depend on the machine hosting the app.

## Supported formats

PDF (text-based), TXT, Markdown, DOCX. Scanned/image-only PDFs require OCR and are not parsed by this version.
