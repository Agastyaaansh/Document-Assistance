# Document-Assistance
![Python](https://img.shields.io/badge/python-3.11+-blue.svg) ![LangChain](https://img.shields.io/badge/LangChain-🦜🔗-green.svg) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg) ![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)
# 📄 GenAI Document Assistant

A **production-ready Retrieval Augmented Generation (RAG) application** that lets you upload PDF documents and ask natural-language questions about them — answered by an OpenAI GPT model, grounded strictly in your document content, with full source-chunk attribution.

Built with **LangChain**, **FAISS**, **OpenAI**, and **Streamlit**.

---

## ✨ Overview

GenAI Document Assistant demonstrates a complete, end-to-end RAG system:

- Upload one or more PDFs
- Extract and chunk their text
- Embed chunks with OpenAI embeddings and store them in a **FAISS** vector database
- Retrieve the most semantically relevant chunks for a user's question
- Inject that context into a carefully engineered prompt
- Generate a grounded, hallucination-resistant answer with **GPT**
- Display exactly which document chunks were used, with page-level citations
- Maintain multi-turn conversational memory across a chat session

This project is designed to be both a **usable tool** and a **clear, well-commented reference implementation** of the core RAG pattern.

---

## 🏗️ Architecture

### Functional Flow

```
 PDF Upload
     │
     ▼
 Text Extraction        (pdfplumber, pypdf fallback)
     │
     ▼
 Text Chunking          (RecursiveCharacterTextSplitter)
     │
     ▼
 Embedding Generation   (OpenAI text-embedding-3-small)
     │
     ▼
 FAISS Vector Storage   (persisted to disk)
     │
     ▼
 User Query ────────────┐
     │                  │
     ▼                  │
 Semantic Retrieval     │  (top-k similarity search)
     │                  │
     ▼                  │
 Context Injection      │  (prompt engineering)
     │                  │
     ▼                  │
 GPT Response Generation│
     │                  │
     ▼                  │
 Answer + Source Chunks ◄┘  (displayed in Streamlit chat UI)
```

### System Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                         Streamlit UI (app.py)                        │
│   ┌────────────┐   ┌────────────┐   ┌──────────────────────────┐     │
│   │  Upload    │   │  Chat      │   │  Source / Download       │     │
│   │  PDFs      │   │  Interface │   │  Attribution Panel        │     │
│   └─────┬──────┘   └─────┬──────┘   └──────────────┬───────────┘     │
└─────────┼────────────────┼─────────────────────────┼─────────────────┘
          │                │                         │
          ▼                ▼                         │
 ┌──────────────┐  ┌───────────────────────────────┐ │
 │ pdf_loader.py │  │        rag_pipeline.py         │◄┘
 │ chunking.py   │─►│  ConversationalRetrievalChain  │
 │ embeddings.py │  │  FAISS Vector Store            │
 └──────────────┘  └───────────────┬─────────────────┘
                                    │
                          ┌─────────┴─────────┐
                          ▼                   ▼
                 ┌─────────────────┐  ┌──────────────────┐
                 │  OpenAI          │  │  OpenAI GPT       │
                 │  Embeddings API  │  │  Chat Model API   │
                 └─────────────────┘  └──────────────────┘
```

---

## 🧰 Tech Stack

| Layer               | Technology                                   |
|---------------------|-----------------------------------------------|
| Language             | Python 3.11+                                  |
| Orchestration        | LangChain                                     |
| Vector Database      | FAISS (`faiss-cpu`)                           |
| LLM                   | OpenAI GPT (`gpt-4o-mini` by default)         |
| Embeddings            | OpenAI (`text-embedding-3-small`)             |
| PDF Parsing           | pdfplumber (primary), pypdf (fallback)        |
| UI                    | Streamlit                                     |
| Config                | python-dotenv                                 |

---

## 📁 Project Structure

```
genai-document-assistant/
│
├── app.py                  # Streamlit UI — upload, chat, source display
├── requirements.txt        # Pinned Python dependencies
├── .env.example             # Environment variable template
├── README.md
│
├── data/                    # (optional) local storage for raw uploaded PDFs
├── vector_store/            # Persisted FAISS index (created at runtime)
│
├── utils/
│   ├── pdf_loader.py         # PDF text extraction (pdfplumber + pypdf)
│   ├── chunking.py           # RecursiveCharacterTextSplitter logic
│   ├── embeddings.py         # OpenAI embedding model configuration
│   └── rag_pipeline.py       # FAISS + ConversationalRetrievalChain orchestration
│
└── screenshots/              # App screenshots for documentation
```

---

## 🚀 Setup Instructions

### 1. Prerequisites

- Python **3.11 or higher**
- An [OpenAI API key](https://platform.openai.com/api-keys)

### 2. Clone / Download the Project

```bash
git clone <your-repo-url> genai-document-assistant
cd genai-document-assistant
```

### 3. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Copy the example file and fill in your OpenAI API key:

```bash
cp .env.example .env
```

Then edit `.env`:

```ini
OPENAI_API_KEY=sk-your-openai-api-key-here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_TEMPERATURE=0.2
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RETRIEVAL_TOP_K=4
VECTOR_STORE_DIR=vector_store
DATA_DIR=data
```

### 6. Run the Application

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**.

---

## 🔑 Environment Variables Reference

| Variable                  | Description                                              | Default                  |
|----------------------------|------------------------------------------------------------|---------------------------|
| `OPENAI_API_KEY`           | Your OpenAI API key (**required**)                        | —                          |
| `OPENAI_CHAT_MODEL`        | Chat model used for answer generation                      | `gpt-4o-mini`             |
| `OPENAI_EMBEDDING_MODEL`   | Embedding model used to vectorize text                     | `text-embedding-3-small`  |
| `OPENAI_TEMPERATURE`       | Sampling temperature (0 = deterministic)                   | `0.2`                      |
| `CHUNK_SIZE`                | Max characters per text chunk                              | `1000`                     |
| `CHUNK_OVERLAP`             | Overlap between consecutive chunks                          | `150`                      |
| `RETRIEVAL_TOP_K`           | Number of chunks retrieved per query                        | `4`                         |
| `VECTOR_STORE_DIR`          | Directory where the FAISS index is persisted                 | `vector_store`             |
| `DATA_DIR`                   | Directory for storing raw uploaded PDFs (optional)            | `data`                      |

---

## 💡 Example Questions

Once you've uploaded and processed a document, try asking:

- *"Summarize the main points of this document."*
- *"What are the key findings or conclusions?"*
- *"Are there any dates, figures, or statistics mentioned?"*
- *"What recommendations does the document make?"*
- *"Explain section 3 in simpler terms."*
- *"Compare what document A and document B say about X."* (multi-PDF)

---

## 🌟 Features

### Core
- ✅ Multi-PDF upload and processing
- ✅ Robust text extraction (dual-engine: pdfplumber + pypdf fallback)
- ✅ Smart recursive chunking with configurable size/overlap
- ✅ OpenAI embeddings + FAISS vector storage (persisted to disk)
- ✅ Semantic similarity search
- ✅ Prompt-engineered, hallucination-resistant answer generation
- ✅ Source chunk display with document name + page number citations
- ✅ Streamlit chat-style interface

### Bonus
- ✅ **Conversation memory** — follow-up questions retain context
- ✅ **Multiple PDF support** — query across a merged knowledge base
- ✅ **Source attribution** — every answer shows its supporting chunks
- ✅ **Chat history** — full session history retained and browsable
- ✅ **Download responses** — export individual answers or full chat history as `.txt`

---

## 🎓 Concepts Demonstrated (Resume Alignment)

This project is a practical demonstration of:

- **Retrieval Augmented Generation (RAG)** — end-to-end grounded QA pipeline
- **LangChain** — `RecursiveCharacterTextSplitter`, `ConversationalRetrievalChain`, `FAISS` vector store integration
- **Embeddings** — OpenAI `text-embedding-3-small` for semantic vector representations
- **Semantic Search** — top-k similarity search over a vector index
- **Vector Databases** — FAISS index build, persistence, and reload
- **Prompt Engineering** — a grounding-focused system prompt that reduces hallucination
- **LLM Integration** — OpenAI GPT chat completions via LangChain
- **Document Question Answering** — page-level source attribution for trust and verifiability

---

## 🖼️ Screenshots

> Add screenshots of the running application here.

| Upload & Processing | Chat Interface | Source Attribution |
|----------------------|------------------|-----------------------|
| `screenshots/upload.png` | `screenshots/chat.png` | `screenshots/sources.png` |

---

## 🛠️ Troubleshooting

- **"OPENAI_API_KEY is not set"** — Make sure you copied `.env.example` to `.env` and filled in a valid key.
- **"No extractable text found"** — The PDF may be a scanned image without an OCR text layer. Try an OCR tool first, or a text-based PDF.
- **Slow first query after upload** — Embedding generation happens once at upload time; subsequent questions only require a lightweight retrieval + generation call.
- **Vector store not persisting** — Ensure the `vector_store/` directory is writable.

---

## 📄 License

This project is provided as a reference implementation for educational and portfolio purposes. Adapt freely for your own use.
