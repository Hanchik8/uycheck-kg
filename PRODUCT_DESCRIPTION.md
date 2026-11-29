# UyCheck KG: Product Overview

Team: Nurlanov Azizkhan, Zhanybekov Nurdos, Abdilazizov Nurmukhamed  
Domain: Residential real estate in Bishkek, Kyrgyzstan  
Live app: https://uycheck-kg.streamlit.app/  
GitHub: https://github.com/Hanchik8/uycheck-kg

## Problem

When buying an apartment in Bishkek, it is hard to tell if an asking price on `house.kg` is fair, whether the seller's description matches reality, and what legal checks apply (for example, DDU risks, GIK mortgage eligibility, or whether apartments even get a "Red Book"). UyCheck KG puts these three checks into one app.

## Core features

1. Market price model (ML): Estimates fair price in USD and $/m² from 8,821 Bishkek listings (`raimbekovm/bishkek-real-estate`, CC BY 4.0) and explains which features pushed the estimate up or down using SHAP.
2. Listing text check (NLP): Reads Russian, Kyrgyz, or English ad text (trained on 7,023 listings) to guess renovation state, pull out deal tags (DDU, PSO, Tech Passport, Red Book, GIK/mortgage), and flag sarcasm, gibberish, or contradictory claims.
3. Legal and GIK Q&A (RAG): Answers questions from 17 official Kyrgyz Republic documents (GIK "Menin Uyum", Law No. 153, Housing Code No. 117, GU Cadastre, DDU rules, KR Tax Code) using local LM Studio (`http://localhost:1234/v1`) for both embeddings and generation. Lists exact source files and refuses questions outside the documents.

## App tabs

- Apartment Check: Enter apartment specs or click one of the preset examples, paste the ad text, ask a question, and get one combined summary with price estimate, SHAP chart, NLP tags, and cited KR legal notes.
- Laws & GIK Q&A: Ask standalone legal/mortgage questions in Russian, Kyrgyz, or English, or ask why the last apartment got that price.
- System & Data: Shows the active LLM and embedding models (LM Studio or fallback API), model benchmark table, and dataset license.

Note: This tool is for reference only and does not replace a notary, an official GU Cadastre extract, or a licensed appraiser.
