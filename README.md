# SENTINEL AI — Neural Message Intelligence & Spam Defense System

**SENTINEL AI** is a local, privacy-first deep learning spam detection application built with **PyTorch (Bidirectional LSTM)**, **Streamlit**, **Plotly**, and **SQLite**. It classifies SMS, email, and suspicious text into **SPAM**, **HAM**, or **UNCERTAIN (Needs Review)** while providing explainable heuristic inspection, batch analysis, live analytics, and human-in-the-loop feedback.

---

## Key Features

1. **Neural Spam Detection Console (`Command Center` & `Live Detection`)**
   - Instant local CPU inference using a trained Bidirectional LSTM + Masked Mean/Max Pooling classifier.
   - Displays verdict, confidence score, raw `P(SPAM)` probability, risk level, character/word counts, and inference latency.
2. **Explainable AI — Heuristic Pattern Analysis**
   - Highlights suspicious text indicators (urgent wording, suspicious links, prize/reward language, personal info requests, financial wording, promotional language, unusual capitalization, repeated punctuation/characters).
   - Clearly separates **model-based classification** from **explanatory heuristics**.
3. **Smart Confidence & Uncertainty Handling**
   - Three decision states: **SPAM**, **HAM**, and **UNCERTAIN (Needs Review)** based on configurable probability thresholds.
4. **Batch Spam Analyzer**
   - Upload `.csv` or `.txt` files (up to 10 MB / 5,000 rows), run batched LSTM inference, filter/search/sort results, and export CSV reports.
5. **Spam Analytics Dashboard**
   - Real-time charts (distribution, confidence histogram, daily/weekly activity, top indicators) computed directly from local SQLite records.
6. **Personal Detection History & Privacy Mode**
   - Local SQLite storage with search, filtering, individual/bulk deletion, CSV export, and optional privacy-conscious masked storage.
7. **Controlled Feedback & Correction System**
   - Mark false positives or false negatives without automatically contaminating the test set or triggering unvalidated retraining.
8. **Model Laboratory**
   - Inspect LSTM architecture, dataset audit stats, training/validation loss & accuracy curves, confusion matrix, ROC curve, vocabulary distribution, and run safe on-demand training.

---

## Project Architecture

```text
.
├── app.py                      # Main Streamlit application & Command Center
├── requirements.txt            # Compatible Python dependencies
├── README.md                   # Documentation & setup guide
├── .gitignore                  # Protects venv, datasets, model binaries, DBs
├── config/
│   └── settings.py             # Paths, hyperparameters, default thresholds
├── models/
│   ├── lstm_model.py           # PyTorch Bidirectional LSTM classifier
│   ├── tokenizer_utils.py      # Text cleaning, vocabulary, sequence padding
│   └── model_metadata.json     # Generated after training (metrics & audit)
├── training/
│   ├── dataset_loader.py       # UCI dataset download, validation, stratified split
│   ├── evaluate.py             # Accuracy, Precision, Recall, F1, ROC-AUC, CM
│   └── train.py                # Leak-free training & artifact persistence
├── services/
│   ├── prediction_service.py   # Local CPU inference & threshold mapping
│   ├── explanation_service.py  # Heuristic indicators & text statistics
│   └── analytics_service.py    # Real-time SQLite analytics aggregation
├── database/
│   ├── schema.sql              # SQLite schema (predictions + feedback_log)
│   └── db_manager.py           # Parameterized SQLite CRUD & CSV export
├── pages/
│   ├── ui_components.py        # Shared dark cyber-intelligence UI components
│   ├── live_detection.py       # Live Detection console
│   ├── batch_analyzer.py       # Bulk CSV/TXT analyzer
│   ├── analytics.py            # Live analytics dashboard
│   ├── history.py              # Local detection history & feedback
│   ├── model_lab.py            # Model Laboratory & on-demand training
│   └── settings.py             # Thresholds, privacy toggle, feedback export
├── assets/
│   └── styles.css              # Custom dark neon theme
├── data/
│   └── .gitkeep                # Local dataset storage
├── scripts/
│   └── setup_and_train.py      # One-command CLI setup & training
└── tests/
    ├── test_preprocessing.py   # Normalization & tokenizer tests
    ├── test_prediction.py      # Inference, thresholds, error handling tests
    └── test_database.py        # SQLite CRUD & feedback tests
```

---

## Dataset Source & Limitations

- **Source:** [UCI SMS Spam Collection Dataset (v1)](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip)
- **Processing:** Validates `ham`/`spam` labels, removes empty/invalid rows, deduplicates `(label, text)` pairs, and performs stratified train/validation/test splitting before tokenizer fitting to prevent data leakage. Class imbalance is handled via `pos_weight` in `BCEWithLogitsLoss`.
- **Limitations:** Trained on short English SMS messages. Long-form emails, non-English messages, or novel phishing domains may produce lower confidence and are routed to the **UNCERTAIN / Needs Review** band when within configured thresholds.

---

## Windows PowerShell Setup & Installation

### 1. Python Environment Note
On Windows with **Python 3.13**, TensorFlow does not provide official wheels. SENTINEL AI uses **PyTorch (CPU)**, which natively supports Python 3.13 on Windows.

### 2. Create & Activate Virtual Environment
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

### 4. Train the LSTM Model (First Run)
```powershell
py scripts/setup_and_train.py
```
This downloads the UCI SMS Spam Collection dataset into `data/`, trains the Bidirectional LSTM, evaluates it on the independent test set, and saves `models/sentinel_lstm.pt`, `models/tokenizer.json`, and `models/model_metadata.json`.

### 5. Launch the Application
```powershell
py -m streamlit run app.py
```

### 6. Run Automated Tests
```powershell
py -m pytest -v
```

---

## Troubleshooting

- **`ExecutionPolicy` blocks `Activate.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` in PowerShell, or invoke `.\.venv\Scripts\python.exe -m streamlit run app.py` directly.
- **"Model Not Trained" banner in UI:** Run `py scripts/setup_and_train.py` or click **Train / Retrain Bidirectional LSTM Model** inside the **Model Laboratory** page.
- **Offline environment during first training:** Manually download `SMSSpamCollection` from UCI and place it at `data/SMSSpamCollection`, then run `py scripts/setup_and_train.py`.
