## PDF Query Answering Chatbot (LangChain + Gemini)

This is a simple RAG app:
- Upload PDF(s)
- Build a vector index (Chroma)
- Ask questions and get answers from Gemini grounded in the PDFs

### Setup

1) Create a `.env` file in the project root (copy from `env.example`) and set:

`GOOGLE_API_KEY=...`

Get a key from Google AI Studio.

2) Install deps (inside your venv):

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

3) Run the app:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

### Notes

- The vector DB is stored in `data/chroma/`.
- If you change PDFs, click **Build / Rebuild Index** again.

