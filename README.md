# LangChain RAG Application — Starter

An early exploration of retrieval-augmented generation using LangChain, OpenAI, FAISS and Streamlit.

**Status:** Starter scaffold. The current application entry point displays a Streamlit header; document ingestion, indexing, retrieval, answer generation and evaluation are not yet implemented in that entry point.

## Run the scaffold

```sh
git clone https://github.com/sandeeplingam1/Build-an-LLM-app-using-LangChain.git
cd Build-an-LLM-app-using-LangChain
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Planned development

- Document loading and chunking.
- Embedding generation and vector retrieval.
- Grounded answers with source attribution.
- Retrieval and response evaluation.
- Environment-based configuration with no committed API keys.

This repository is a learning scaffold, not a deployed RAG service.
