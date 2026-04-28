# mini-rag

## Quick Start

1) Install dependencies

```bash
pip install -r requirements.txt
```

2) Configure env

```bash
cp .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY`.

3) Run

```bash
python3 mini_rag.py
```

## Commands

- `:reload` rebuilds the FAISS index from `sample.pdf`
- `:sources` shows the last retrieved chunks
- `exit` or `quit` exits
