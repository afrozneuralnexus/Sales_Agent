# ⚡ RAG Sales Knowledge Assistant

> A fully local, open-source Retrieval-Augmented Generation (RAG) system for sales teams.  
> **No API keys. No cloud. No login. Zero cost after setup.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🚀 What It Does

Upload your sales documents (PDFs, Excel, CSV) and ask natural language questions:

- *"What are the top-selling products by Q3 revenue?"*
- *"Summarise the enterprise pricing tiers."*
- *"Which deals are currently in negotiation?"*
- *"What regions does Sarah Chen cover?"*

The AI retrieves the most relevant sections of your documents and generates accurate, grounded answers using a local LLM — without sending any data to external services.

---

## 🏗 Architecture

```
User Question
     │
     ▼
┌─────────────────┐
│  Streamlit UI   │  ← Modern dark-theme chat interface
└────────┬────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────────────────────┐
│  Vector Search  │◄───│  FAISS Index (local disk)     │
│  (Retriever)    │    │  + all-MiniLM-L6-v2 embeddings│
└────────┬────────┘    └──────────────────────────────┘
         │ Top-K chunks
         ▼
┌─────────────────┐    ┌──────────────────────────────┐
│  LLM Generation │◄───│  Ollama (local)               │
│  (RAG Chain)    │    │  Mistral 7B / Llama 3 / Phi-3 │
└────────┬────────┘    └──────────────────────────────┘
         │
         ▼
    Grounded Answer
```

---

## 📦 Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **LLM** | Ollama (Mistral 7B / Llama 3 / Phi-3) | Free, local, no login |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Fast, high quality, 22MB |
| **Vector DB** | FAISS (Facebook AI Similarity Search) | Production-grade, local |
| **Framework** | LangChain 0.2 | Battle-tested RAG tooling |
| **Frontend** | Streamlit | Rapid, Python-native UI |
| **PDF** | pdfplumber + pypdf | Table-aware PDF extraction |
| **Excel/CSV** | pandas + openpyxl | Full spreadsheet support |

---

## ⚡ Quick Start

### 1 — Clone / download the project

```bash
git clone <repo-url>
cd rag-sales-assistant
```

### 2 — Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3 — Install Ollama

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows → https://ollama.com/download
```

### 4 — Pull an LLM

```bash
# Recommended (best balance)
ollama pull mistral

# Alternatives
ollama pull llama3       # Meta's model, strong reasoning
ollama pull phi3         # Smallest, good for low-RAM machines
ollama pull llama3.2     # Compact Llama
```

### 5 — Start Ollama server

```bash
ollama serve   # Keep this running in a separate terminal
```

### 6 — Launch the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📁 Project Structure

```
rag-sales-assistant/
├── app.py                      # Streamlit frontend (main entry point)
├── ingest.py                   # CLI batch ingestion script
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py   # PDF, Excel, CSV → LangChain Documents
│   ├── vector_store.py         # FAISS index management + embeddings
│   └── rag_chain.py            # Ollama LLM + RAG prompt pipeline
│
├── data/
│   └── sample_sales_data.csv   # Demo dataset
│
└── vectorstore/                # Auto-created: persisted FAISS index
```

---

## 🔄 CLI Batch Ingestion

For large document sets, use the CLI ingester directly:

```bash
# Ingest a single file
python ingest.py data/annual_report.pdf

# Ingest an entire folder
python ingest.py data/

# Reset and re-ingest
python ingest.py --reset data/

# Custom chunk settings
python ingest.py --chunk-size 1000 --chunk-overlap 200 data/
```

---

## 🎛 Configuration Options

All configurable from the sidebar in the UI:

| Setting | Default | Description |
|---------|---------|-------------|
| **Model** | Mistral | Ollama LLM to use |
| **Top-K** | 5 | Number of chunks retrieved per query |
| **Temperature** | 0.1 | LLM creativity (lower = more factual) |
| **Show Sources** | On | Display source file + page references |
| **Show Context** | Off | Show raw context passed to LLM |

---

## 🗂 Supported Document Types

| Format | Notes |
|--------|-------|
| `.pdf` | Text + embedded tables extracted via pdfplumber |
| `.xlsx` | Each sheet processed separately |
| `.xls` | Legacy Excel format supported |
| `.csv` | Full column/row processing with metadata |

---

## 🔧 Troubleshooting

**Ollama not connecting?**
```bash
# Check if running
ollama list

# Restart
pkill ollama && ollama serve
```

**Model not found?**
```bash
ollama pull mistral   # or llama3, phi3
```

**Out of RAM?**  
Switch to `phi3` (2.2 GB) or `llama3.2` (2 GB) in the sidebar.

**PDF text not extracting?**  
Ensure the PDF is not scanned/image-only. For OCR, consider adding `pytesseract`.

---

## 📝 License

MIT License — free for personal and commercial use.

---

## 🙏 Credits

- [Ollama](https://ollama.com) — Local LLM runtime
- [LangChain](https://langchain.com) — RAG framework
- [FAISS](https://github.com/facebookresearch/faiss) — Vector search
- [Sentence Transformers](https://sbert.net) — Embeddings
- [Streamlit](https://streamlit.io) — UI framework
