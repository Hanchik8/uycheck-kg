# Dataset Card: UyCheck KG

Team: Nurlanov Azizkhan, Zhanybekov Nurdos, Abdilazizov Nurmukhamed  
Course: Generative AI (Fall 2026), Ala-Too International University

## 1. Sources and license

- Main dataset (ML + NLP): `raimbekovm/bishkek-real-estate` on Hugging Face (https://huggingface.co/datasets/raimbekovm/bishkek-real-estate). Collected from public Bishkek apartment listings on `house.kg`. License: CC BY 4.0.
- RAG documents (17 markdown files in `data/rag_docs/`): compiled from public Kyrgyz Republic sources:
  - OJSC State Mortgage Company (GIK KR, "Menin Uyum"): https://gik.kg
  - Law of KR No. 153 (State Registration of Rights to Immovable Property) and Housing Code No. 117: https://cbd.minjust.gov.kg
  - GU Cadastre: https://gosreg.gov.kg
  - State Tax Service of KR (Tax Code Art. 409 and 1-year sale tax rule): https://sti.gov.kg

## 2. Size and structure

- Raw table: 8,821 rows, 60 columns (12.08 MB CSV).
- Cleaned ML dataset: 8,758 rows after dropping 63 outliers/rentals outside $15k-$900k or $450-$4,500/m². Split 80/20 with `seed = 42` (7,006 train, 1,752 test).
- Target column: `price_usd` (median $98,000; median $1,557/m²; median area 69.0 m²).
- Features used: `area`, `rooms`, `floor`, `total_floors`, `floor_ratio`, `area_per_room`, `year_built`, `building_age`, `district`, `house_type` (`монолит` 4,787, `кирпич` 2,737, `панель` 1,264), `building_series`, `condition`, `heating`, `jk_class`, Haversine distance to Ala-Too Square and South Magistral, plus binary document flags (`ДДУ`, `Красная книга`, `техпаспорт`).
- NLP subset: 7,023 Russian/Kyrgyz descriptions longer than 20 characters across 5 condition labels: `евроремонт` (3,020), `под самоотделку (псо)` (2,519), `хорошее` (1,044), `среднее` (300), `не достроено` (140).

## 3. Privacy

Before training, identifying fields (`id`, `listing_id`, `url`, `has_phone`, `address`, seller/source metadata) are removed. Only apartment specs, district names, and approximate coordinates are kept.

## 4. Limitations and biases

1. Asking vs. closing prices: `house.kg` shows listing prices, while final deals in Bishkek often close 3-8% lower after negotiation.
2. Uneven district coverage: New-build areas like Magistral (2,012 rows, ~23% of the data) have many samples, whereas smaller districts have fewer rows and higher prediction variance.
3. Scope: Covers Bishkek apartments only. It does not apply to Osh, regional towns, houses, or commercial spaces, and prices shift over time with market supply and exchange rates.
4. Self-reported NLP labels: Sellers choose their own renovation tag, and rare classes (`не достроено`: 140, `среднее`: 300) are much smaller than `евроремонт` (3,020). To avoid overconfident guesses, predictions under 0.55 confidence or sarcastic/off-topic texts are flagged as uncertain.
5. Legal note: RAG answers summarize public KR rules for quick orientation and do not replace a notary or an official GU Cadastre check.
