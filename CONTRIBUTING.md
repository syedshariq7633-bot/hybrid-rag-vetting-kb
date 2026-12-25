# Contributing to Hybrid RAG Knowledge Base

Thank you for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/syedshariq7633-bot/hybrid-rag-vetting-kb.git
cd hybrid-rag-vetting-kb
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Quality Checks Before Opening a PR

1. Run linter and formatter checks:
   ```bash
   ruff check src tests
   ruff format --check src tests
   ```
2. Run unit, integration, and golden evaluation suites:
   ```bash
   pytest -m "unit or integration"
   pytest -m eval
   ```
3. Verify any changes to retrieval parameters or chunking preserve **100% verbatim citation verification** and do not regress `Recall@5` or `MRR@5`.
