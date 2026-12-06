-- SENTINEL AI Local SQLite Schema

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_text TEXT NOT NULL,
    message_preview TEXT NOT NULL,
    prediction TEXT NOT NULL CHECK (prediction IN ('SPAM', 'HAM', 'UNCERTAIN')),
    raw_probability REAL NOT NULL,
    confidence REAL NOT NULL,
    risk_level TEXT NOT NULL,
    risk_indicators TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    word_count INTEGER NOT NULL,
    processing_ms REAL NOT NULL,
    user_feedback TEXT DEFAULT NULL,
    feedback_timestamp TEXT DEFAULT NULL,
    source TEXT NOT NULL DEFAULT 'live',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_label ON predictions(prediction);

CREATE TABLE IF NOT EXISTS feedback_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER,
    message_text TEXT NOT NULL,
    original_prediction TEXT NOT NULL,
    corrected_label TEXT NOT NULL CHECK (corrected_label IN ('SPAM', 'HAM')),
    notes TEXT NOT NULL DEFAULT '',
    exported INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback_log(created_at DESC);
