
import os
import json
import numpy as np
import pandas as pd
import re
import string
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, GRU, Dense, Dropout, Concatenate, GlobalMaxPooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

import warnings
warnings.filterwarnings("ignore")

# ----------------- CONFIG -----------------
DATA_PATH = "Dataset/News_Category_Dataset_v3.json"   # path to your JSON
TEXT_FIELD = None
LABEL_FIELD = None

# keep only these classes
CLASSES_USED = ["sports", "business", "politics", "entertainment", "tech"]

# sample after filtering
SAMPLE_SIZE = 100000   # lower for less RAM e.g. 3000

MAX_NUM_WORDS = 20000
MAX_SEQUENCE_LENGTH = 150
EMBEDDING_DIM = 128
TFIDF_MAX_FEATURES = 10000
SVD_DIM = 50

TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 64
EPOCHS = 50

MODEL_OUTPUT_DIR = "output_model"
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
# ------------------------------------------

def load_json_to_df(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    with open(path, "r", encoding="utf8") as f:
        raw = f.read().strip()
    # try array or newline-delimited
    try:
        if raw.startswith("["):
            records = json.loads(raw)
        else:
            # try JSON lines (one JSON object per line)
            records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except Exception as e:
        raise ValueError("Unable to parse JSON: " + str(e))
    return pd.DataFrame(records)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"\S+@\S+", " ", s)
    s = s.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def auto_detect_fields(df):
    text_cols = [c for c in df.columns if c.lower() in ("text","article","content","headline","body")]
    label_cols = [c for c in df.columns if c.lower() in ("label","category","class","target")]
    tcol = text_cols[0] if text_cols else None
    lcol = label_cols[0] if label_cols else None
    return tcol, lcol

def prepare_tfidf(texts, max_features=TFIDF_MAX_FEATURES):
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1,2), stop_words='english')
    X = tfidf.fit_transform(texts)   # sparse matrix
    return tfidf, X

def clustering_fusion_on_sparse(X_tfidf, svd_dim=SVD_DIM):
    # TruncatedSVD (works with sparse input)
    svd = TruncatedSVD(n_components=min(svd_dim, X_tfidf.shape[1]-1), random_state=RANDOM_STATE)
    X_reduced = svd.fit_transform(X_tfidf)   # dense (n_samples, svd_dim)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_reduced)

    # DBSCAN (may output -1 for noise)
    db = DBSCAN(eps=0.8, min_samples=6, n_jobs=-1)
    db_labels = db.fit_predict(X_scaled)

    # GMM with small model selection
    best_gmm = None
    best_bic = np.inf
    for k in range(2, 7):
        try:
            g = GaussianMixture(n_components=k, covariance_type='diag', random_state=RANDOM_STATE, max_iter=200)
            g.fit(X_scaled)
            bic = g.bic(X_scaled)
            if bic < best_bic:
                best_bic = bic
                best_gmm = g
        except Exception:
            continue
    if best_gmm is None:
        best_gmm = GaussianMixture(n_components=3, covariance_type='diag', random_state=RANDOM_STATE).fit(X_scaled)

    gmm_labels = best_gmm.predict(X_scaled)
    return db_labels, gmm_labels, svd, scaler, best_gmm

def make_cluster_features(db_labels, gmm_labels):
    dfc = pd.DataFrame({"db": db_labels, "gmm": gmm_labels})
    enc = OneHotEncoder(handle_unknown='ignore')
    try:
        cluster_feats = enc.fit_transform(dfc)
    except Exception:
        # fallback: if encoder fails, just use labels as numeric
        cluster_feats = dfc.values
    cluster_feats = np.asarray(cluster_feats)
    if cluster_feats.ndim == 1:
        cluster_feats = cluster_feats.reshape(-1, 1)
    return cluster_feats, enc

def build_hybrid_model(vocab_size, seq_len, embedding_dim, numeric_dim, num_classes):
    seq_input = Input(shape=(seq_len,), name="seq_input")
    x = Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=seq_len)(seq_input)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = GRU(64, return_sequences=True)(x)
    x = GlobalMaxPooling1D()(x)
    x = Dropout(0.3)(x)

    num_input = Input(shape=(numeric_dim,), name="meta_input")
    combined = Concatenate()([x, num_input])
    combined = Dense(128, activation='relu')(combined)
    combined = Dropout(0.3)(combined)
    combined = Dense(64, activation='relu')(combined)
    out = Dense(num_classes, activation='softmax')(combined)

    model = Model(inputs=[seq_input, num_input], outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print("Loading JSON...")
    df = load_json_to_df(DATA_PATH)
    print("Total records:", len(df))

    # auto-detect fields
    global TEXT_FIELD, LABEL_FIELD
    if TEXT_FIELD is None or LABEL_FIELD is None:
        tcol, lcol = auto_detect_fields(df)
        TEXT_FIELD = TEXT_FIELD or tcol
        LABEL_FIELD = LABEL_FIELD or lcol

    if TEXT_FIELD is None or LABEL_FIELD is None:
        raise RuntimeError("Could not auto-detect text/label fields. Set TEXT_FIELD and LABEL_FIELD.")

    # keep only required columns
    df = df[[TEXT_FIELD, LABEL_FIELD]].dropna().copy()

    # normalize label strings and filter to desired classes
    df[LABEL_FIELD] = df[LABEL_FIELD].astype(str).str.lower().str.strip()
    df = df[df[LABEL_FIELD].isin(CLASSES_USED)].copy()
    df.reset_index(drop=True, inplace=True)
    if len(df) == 0:
        raise RuntimeError("No records left after filtering classes: " + str(CLASSES_USED))
    print("Records after filtering classes:", len(df))

    # sample after filtering (keeps class distribution better)
    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"Sampled down to {len(df)} records.")

    # clean text
    df['text_clean'] = df[TEXT_FIELD].astype(str).map(clean_text)

    # encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[LABEL_FIELD])
    classes = list(label_encoder.classes_)
    num_classes = len(classes)
    print("Classes used:", classes, "| num_samples:", len(df))

    # TF-IDF (sparse)
    print("Computing TF-IDF (sparse)...")
    tfidf_vectorizer, X_tfidf = prepare_tfidf(df['text_clean'].tolist(), TFIDF_MAX_FEATURES)

    # Clustering fusion (DBSCAN + GMM) on SVD reduced TF-IDF
    print("Running clustering (TruncatedSVD -> DBSCAN + GMM)...")
    db_labels, gmm_labels, svd_obj, scaler_obj, gmm_obj = clustering_fusion_on_sparse(X_tfidf, svd_dim=SVD_DIM)
    cluster_feats, cluster_encoder = make_cluster_features(db_labels, gmm_labels)
    print("cluster_feats.shape:", cluster_feats.shape)

    # Tokenizer + sequences
    print("Preparing tokenizer + sequences...")
    tokenizer = Tokenizer(num_words=MAX_NUM_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['text_clean'].tolist())
    X_seq = pad_sequences(tokenizer.texts_to_sequences(df['text_clean'].tolist()),
                          maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    print("X_seq.shape:", X_seq.shape)

    # Use the same svd_obj and scaler_obj (fitted in clustering) to create numeric TF-IDF meta features
    print("Creating TF-IDF meta features (using clustering SVD & scaler)...")
    tfidf_meta = svd_obj.transform(X_tfidf)   # shape (n_samples, SVD_DIM)
    tfidf_meta_scaled = scaler_obj.transform(tfidf_meta)

    # Ensure both cluster_feats and tfidf_meta_scaled are dense 2D numpy arrays
    cluster_feats, cluster_encoder = make_cluster_features(db_labels, gmm_labels)
    print("cluster_feats.shape (raw):", getattr(cluster_feats, "shape", None))

    # Defensive fallback if cluster_feats ended scalar
    if not isinstance(cluster_feats, np.ndarray) or cluster_feats.ndim < 2:
        cluster_feats = np.array(db_labels).reshape(-1, 1)
        print("⚠️ Cluster features reset to db_labels only:", cluster_feats.shape)

    # Align number of samples (defensive). All arrays must have same n_samples
    n_samples = len(y)
    n_seq = X_seq.shape[0]
    n_cf = cluster_feats.shape[0]
    n_tf = tfidf_meta_scaled.shape[0]
    print("n_samples label/seq/cluster_feats/tfidf_meta:", n_samples, n_seq, n_cf, n_tf)

    # If any differ, truncate to minimum
    min_n = min(n_samples, n_seq, n_cf, n_tf)
    if min_n <= 0:
        raise RuntimeError("No samples to train on after alignment.")

    if n_samples != min_n:
        y = y[:min_n]
    if n_seq != min_n:
        X_seq = X_seq[:min_n]
    if n_cf != min_n:
        cluster_feats = cluster_feats[:min_n]
    if n_tf != min_n:
        tfidf_meta_scaled = tfidf_meta_scaled[:min_n]

    # Now safe to hstack
    X_meta = np.hstack([cluster_feats, tfidf_meta_scaled])
    print("X_meta.shape:", X_meta.shape)

    # Train-test split (stratified by y)
    X_seq_train, X_seq_test, X_meta_train, X_meta_test, y_train, y_test = train_test_split(
        X_seq, X_meta, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("Train / Test sizes:", X_seq_train.shape[0], X_seq_test.shape[0])

    # Build hybrid model
    vocab_size = min(MAX_NUM_WORDS, len(tokenizer.word_index) + 1)
    numeric_dim = X_meta.shape[1]
    print("Building model: vocab_size={}, seq_len={}, numeric_dim={}, num_classes={}".format(
        vocab_size, MAX_SEQUENCE_LENGTH, numeric_dim, num_classes))
    model = build_hybrid_model(vocab_size=vocab_size, seq_len=MAX_SEQUENCE_LENGTH,
                               embedding_dim=EMBEDDING_DIM, numeric_dim=numeric_dim,
                               num_classes=num_classes)
    model.summary()

    # Callbacks
    ckpt_path = os.path.join(MODEL_OUTPUT_DIR, "best_model.h5")
    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1)
    ]

    # Train
    print("Starting training...")
    history = model.fit(
        {"seq_input": X_seq_train, "meta_input": X_meta_train},
        y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2
    )

    # Evaluate
    print("Evaluating on test set...")
    preds_proba = model.predict({"seq_input": X_seq_test, "meta_input": X_meta_test}, batch_size=128)
    preds = np.argmax(preds_proba, axis=1)
    acc = accuracy_score(y_test, preds)
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=label_encoder.classes_))

    cm = confusion_matrix(y_test, preds)
    print("Confusion matrix:\n", cm)

    # Save model + artifacts
    print("Saving artifacts...")
    model.save(os.path.join(MODEL_OUTPUT_DIR, "final_model.h5"))
    import pickle
    with open(os.path.join(MODEL_OUTPUT_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(MODEL_OUTPUT_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(label_encoder, f)
    with open(os.path.join(MODEL_OUTPUT_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(tfidf_vectorizer, f)
    with open(os.path.join(MODEL_OUTPUT_DIR, "cluster_encoder.pkl"), "wb") as f:
        pickle.dump(cluster_encoder, f)
    with open(os.path.join(MODEL_OUTPUT_DIR, "svd_obj.pkl"), "wb") as f:
        pickle.dump(svd_obj, f)
    with open(os.path.join(MODEL_OUTPUT_DIR, "scaler_obj.pkl"), "wb") as f:
        pickle.dump(scaler_obj, f)

    # Save confusion matrix plot
    try:
        plt.figure(figsize=(8,6))
        plt.imshow(cm, interpolation='nearest')
        plt.title("Confusion matrix")
        plt.ylabel('True label'); plt.xlabel('Predicted label')
        plt.colorbar()
        ticks = np.arange(len(label_encoder.classes_))
        plt.xticks(ticks, label_encoder.classes_, rotation=45)
        plt.yticks(ticks, label_encoder.classes_)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_OUTPUT_DIR, "confusion_matrix.png"))
        plt.close()
        print("Saved confusion matrix to:", os.path.join(MODEL_OUTPUT_DIR, "confusion_matrix.png"))
    except Exception as e:
        print("Could not save confusion matrix:", e)

    print("Done. Artifacts saved to", MODEL_OUTPUT_DIR)

if __name__ == "__main__":
    main()

