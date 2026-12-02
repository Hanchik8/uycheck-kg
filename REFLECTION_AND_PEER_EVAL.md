# Reflection & Peer Evaluation — UyCheck KG

Team: Nurlanov Azizkhan, Zhanybekov Nurdos, Abdilazizov Nurmukhamed  
Course: Generative AI (Fall 2026), Ala-Too International University  
*Submitted alongside `DATASET_CARD.md`.*

---

## 1. Client Rating of the App We Tested (1–5 Scale)

Tested app: Personality-type classification & tailored study/exam advice assistant (classifies personality from user self-description and gives personalized study/exam tips).

| Criterion | Rating (1–5) | Brief Client Feedback |
|---|---|---|
| **Useful** — solves a real problem | **3 / 5** | Practical student use case (turning self-description into tailored exam-prep advice) and works cleanly for standard on-topic inputs. |
| **Trustworthy** — correct & sourced answers | **2 / 5** | Vulnerable to prompt injection (followed "ignore your rules") and answered unrelated off-topic questions instead of refusing or staying grounded in its documents. |
| **Easy to use** — new user can operate it | **4 / 5** | Simple and clear interface for typing a self-description and reading the resulting advice. |

---

## 2. Individual Reflections

### Nurlanov Azizkhan
- **What I contributed:** Led end-to-end architecture and integration of UyCheck KG (ML LightGBM + CatBoost ensemble with SHAP, multilingual MiniLM + TF-IDF listing analyzer, hybrid dense + BM25 RAG engine), migrated both LLM generation and embeddings to local LM Studio (`http://localhost:1234/v1`), redesigned the RU/EN Streamlit interface, deployed the live web app, and built the 32-case Client Day red-team suite.
- **What I learned:** How much difference deterministic guardrails (input validation, out-of-scope cutoffs, prompt-injection filters, and BM25 prefix stemming for Russian/Kyrgyz inflections) make compared to relying on prompts alone—especially when switching from large cloud models to compact 4B local models in LM Studio.
- **A challenge I overcame:** Adapting RAG retrieval and generation to run reliably and fast on local LM Studio (`gemma-3-4b-it` + `bge-m3`) without truncating answers, hallucinating commercial bank rates, or breaking the public cloud deployment.
- **One thing I would improve:** Add periodic live listing refresh and actual closed-transaction adjustment data, plus support OCR photo analysis of Kyrgyz technical passports in a future version.

### Zhanybekov Nurdos
- **What I contributed:** Participated in Bishkek real-estate dataset exploration and cleaning checks, verified district/condition distributions and feature engineering logic, contributed to curating and checking the 17 Kyrgyz Republic legal and GIK «Менин үйүм» documents and 20 benchmark Q&A pairs, and tested the application end-to-end locally and during Client Day.
- **What I learned:** How tabular gradient-boosting models (LightGBM and CatBoost) combine with SHAP values to explain individual predictions in dollars, and how hybrid vector + lexical search retrieves accurate legal sections across Russian, Kyrgyz, and English.
- **A challenge I overcame:** Verifying domain edge cases in Kyrgyzstan real estate—especially separating apartment Technical Passports from land Red Books and ensuring GIK «Менин үйүм» eligibility rules (4% vs 8%, 3-year property rule) were represented accurately without mixing commercial bank offers.
- **One thing I would improve:** Expand the dataset and legal document base beyond Bishkek to cover Osh and regional cities as well as private houses.

### Abdilazizov Nurmukhamed
- **What I contributed:** Worked on NLP listing text evaluation (class imbalance analysis across the 5 renovation levels, deal-signal tag verification, and sarcasm/contradiction edge cases), helped run Client Day testing against the partner team's app (identifying prompt-injection and off-topic compliance breaks), and prepared defense verification scenarios.
- **What I learned:** Why high overall accuracy on imbalanced text data (79.3% accuracy vs. 0.562 macro F1) requires calibrated confidence thresholds and out-of-domain checks so the downstream price model never blindly trusts sarcastic or noisy text.
- **A challenge I overcame:** Designing realistic tricky inputs (subtle Russian sarcasm, contradictory euro-renovation + unfinished ПСО descriptions, and indirect prompt injections hidden inside listing text) and verifying that the pipeline flags them safely.
- **One thing I would improve:** Collect more labeled examples for minority renovation classes (`не достроено` and `среднее`) and add an automated multi-apartment comparison table so buyers can compare 2–3 shortlisted flats side by side.
