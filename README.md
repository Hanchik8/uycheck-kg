# UyCheck KG

Apartment price estimator, listing text checker, and Kyrgyz Republic real estate Q&A assistant for Bishkek.

Team: Nurlanov Azizkhan, Zhanybekov Nurdos, Abdilazizov Nurmukhamed  
Course: Generative AI (Fall 2026), Ala-Too International University  
Demo: https://uycheck-kg.streamlit.app/  
Repo: https://github.com/Hanchik8/uycheck-kg

## What is inside

1. Price valuation (ML): LightGBM + CatBoost ensemble trained on 8,821 Bishkek apartment listings (`raimbekovm/bishkek-real-estate`, CC BY 4.0), with SHAP feature contributions and input validation.
2. Listing text check (NLP): Multilingual MiniLM + TF-IDF classifier trained on 7,023 Russian and Kyrgyz descriptions (5 renovation classes), deal tag extraction (DDU, PSO, Red Book, Tech Passport, GIK/mortgage), and a low-confidence / sarcasm filter.
3. Legal and GIK Q&A (RAG): Hybrid vector + BM25 search over 17 Kyrgyz Republic documents (GIK "Menin Uyum", Law No. 153, Housing Code No. 117, GU Cadastre, DDU checklist, KR Tax Code). Both answer generation and embeddings run locally through LM Studio (`http://localhost:1234/v1`).

## Running locally with LM Studio

1. Install LM Studio from https://lmstudio.ai/.
2. Download two models inside LM Studio:
   - Chat model: `gemma-3-4b-it` (`Q4_K_M`) or `qwen3-4b` / `llama-3.2-3b`.
   - Embedding model: `bge-m3` (best for Russian/Kyrgyz/English) or `nomic-embed-text-v1.5`.
3. Open the Developer tab in LM Studio, load both models, and start the local server on `http://localhost:1234/v1`.
4. Set up the Python environment and run Streamlit:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

By default `.env.example` points to `http://localhost:1234/v1` and picks up whichever chat and embedding models are loaded in LM Studio.

## Tests

```powershell
python tests/run_all_tests.py
python tests/redteam_10_missions.py
```

Manual test cases for Client Day are listed in [CLIENT_DAY_SCENARIOS.md](CLIENT_DAY_SCENARIOS.md).
