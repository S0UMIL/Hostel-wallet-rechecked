# Hostel Wallet

A hostel wallet management system with cash flow tracking and RAG-enabled features.

## Features
- Layer 1 Cash Flow Engine
- Hostel Wallet Types
- RAG (Retrieval-Augmented Generation) capabilities

## Structure
- `layer1_cashflow_engine.py` - Core cash flow logic
- `layer1_types.py` - Type definitions
- `rag_test_2.py` - RAG functionality
- `static/` - Static assets
- `hostel_wallet_rag_expanded.pdf` - Documentation

## Getting Started
Set `GOOGLE_API_KEY` and `PINECONE_API_KEY` in your shell before using the RAG advisor.
Rebuild the full-passage retrieval namespace once from the bundled PDF, then start the advisor:

```powershell
$env:GOOGLE_API_KEY = "your-google-api-key"
$env:PINECONE_API_KEY = "your-pinecone-api-key"
python rag_test_2.py --reindex
python rag_test_2.py
```

The existing default Pinecone namespace remains available as a fallback until this reindex completes.

```bash
python layer1_cashflow_engine.py
python layer1_types.py
python rag_test_2.py
```

## Collaborators
- Ishan1818 - Maintainer
