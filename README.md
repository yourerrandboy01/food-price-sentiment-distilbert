# Public Sentiment Classification on Food Prices (Social Media X) Using DistilBERT

Undergraduate Thesis (*Tugas Akhir*) — Bachelor of Data Science, School of Computing, Telkom University (2025)  
**Author:** Nauval Azmi Silalahi

---

## Project Overview
This project implements and evaluates **DistilBERT** (`distilbert-base-uncased`) to classify public sentiment regarding staple food price fluctuations (rice, chili, cooking oil, sugar, etc.) in Indonesia on social media platform **X**.

Building upon prior RoBERTa-based research on the same domain, this study investigates how preprocessing order, train-test split ratios (**80:20** vs. **70:30**), and four distinct fine-tuning/hyperparameter configurations impact classification accuracy, stability, and computational efficiency across **10 experimental runs** per setup.

---

## Repository Structure

```text
food-price-sentiment-distilbert/
├── README.md
├── 01_eda_and_labeling/
│   ├── 01_translation_first_eda_labeling.ipynb
│   └── 02_preprocessing_first_eda_labeling.ipynb
└── 02_distilbert_experiments/
    ├── 01_distilbert_default_hf.ipynb
    ├── 02_distilbert_paper_standard_ft.ipynb
    ├── 03_distilbert_random_search.ipynb
    └── 04_distilbert_bayesian_optimization.ipynb
```

---

## Dataset & Pipeline Methodology

### 1. Dataset Overview
* **Source:** 1,333 anonymized Indonesian X posts discussing food prices (mean length: 22.36 words before preprocessing; 24.94 words after translation).
* **Text Cleaning:** Case folding, removal of URLs, user mentions (`@`), hashtags (`#`), emojis/non-ASCII symbols, and punctuation/whitespace normalization (preserving stopwords and word forms for Transformer contextual attention).
* **Lexicon-Based Majority Voting:** Automated binary labeling (**Positive** vs. **Negative**) combining three English sentiment lexicons—**VADER**, **TextBlob**, and **SentiWordNet**—via majority vote.

### 2. Preprocessing Order Comparison (`01_eda_and_labeling/`)
Two pipeline sequences were compared before selecting the primary dataset for modeling:
* **Pipeline 1 (Translation-First):** Translate raw Indonesian text to English → Clean noise → Lexicon labeling (`47.9% Positive` / `52.1% Negative`).
* **Pipeline 2 (Preprocessing-First — Selected):** Clean Indonesian text first → Translate to English → Lexicon labeling (`49.2% Positive` / `50.8% Negative`). Cleaning noise prior to translation produced a cleaner vocabulary and a more balanced class distribution.

---

## Experimental Setup & Hyperparameter Search Space
All models were trained using **AdamW** for up to **10 epochs** with **Early Stopping** (`patience = 3`) and evaluated over **10 independent runs** per data split ratio (`80:20` and `70:30`):

| Parameter | Search Space / Configuration |
| :--- | :--- |
| **Model Backbone** | `distilbert-base-uncased` (6 layers, 768 hidden, 12 heads, 66M params) |
| **Learning Rate** | Continuous `[1e-5, 5e-5]` (or fixed default `5e-5`) |
| **Batch Size** | Discrete `{16, 32, 64}` (or default `8`) |
| **Weight Decay** | Continuous `[0.01, 0.05]` (or default `0`) |
| **Data Splits** | `80:20` and `70:30` |

---

## Key Results (Preprocessing-First Pipeline)

### Best Single-Run & 10-Run Average Accuracy Comparison

| Fine-Tuning Strategy | Best Split | Best Hyperparameters (`LR` / `BS` / `WD`) | Best Accuracy | 10-Run Avg (80:20) | 10-Run Avg (70:30) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Standard Default (Hugging Face)** | **80:20** | `5e-5` / `8` / `0` | **85.02%** | **76.33%** | **75.68%** |
| **Random Search** | **80:20** | `2.84e-5` / `32` / `0.0150` | **81.27%** | **77.30%** | **75.53%** |
| **Paper-Based Standard FT** | **70:30** | `5e-5` / `16` (80:20) / `0.01` | **79.50%** | **75.69%** | **73.25%** |
| **Bayesian Optimization** | **80:20** | `2.62e-5` / `16` / `0.0162` | **78.28%** | **74.98%** | **73.58%** |

### Best Model Classification Report (`Default HF — 80:20 Split, Run 10`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negative** | 0.89 | 0.81 | 0.85 | 136 |
| **Positive** | 0.82 | 0.89 | 0.85 | 131 |
| **Accuracy** | — | — | **0.85** | **267** |
| **Macro Avg** | 0.85 | 0.85 | 0.85 | 267 |
| **Weighted Avg** | 0.85 | 0.85 | 0.85 | 267 |

---

## Key Takeaways
1. **80:20 Split Outperforms 70:30:** Providing 80% training data consistently yielded higher peak and average accuracy across every optimization strategy.
2. **Standard Configurations Remain Competitive:** Hugging Face's default fine-tuning setup achieved the highest single-run accuracy (**85.02%**, F1 **0.85**), while Random Search achieved the highest 10-run average accuracy (**77.30%** on 80:20).
3. **Lightweight Efficiency:** DistilBERT delivered strong sentiment classification performance on noisy social media text while retaining a 40% smaller parameter footprint and faster training/inference than full-size BERT/RoBERTa architectures.

---

## Tech Stack
* **Environment:** Google Colab (GPU)
* **Deep Learning & NLP:** Python, PyTorch, Hugging Face `transformers`, `DistilBERT`
* **Lexicon Labeling & Data Analysis:** `NLTK` (`VADER`, `SentiWordNet`), `TextBlob`, `Pandas`, `NumPy`, `Scikit-Learn`, `Matplotlib` / `WordCloud`
