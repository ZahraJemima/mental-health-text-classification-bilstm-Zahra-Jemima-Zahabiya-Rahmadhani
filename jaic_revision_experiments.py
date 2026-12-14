# -*- coding: utf-8 -*-
"""
Additional experiments for the JAIC revision
(BiLSTM + GloVe + additive attention, Sentiment Analysis for Mental Health dataset)

Run in Google Colab with a GPU runtime (Runtime > Change runtime type > T4 GPU).
Estimated time: about 2 hours for 5 configurations x 5 seeds on a T4.

What it produces (folder OUT_DIR):
  class_distribution.csv        -> Table 1 (raw / final class counts)
  split_audit.json              -> leakage audit (cross-split duplicates after preprocessing)
  runs.csv                      -> every run (config x seed), overall metrics
  summary_mean_sd.csv           -> Table 6 (mean +/- SD per configuration)
  per_class_mean.csv            -> Table 8 / Table 9 (per-class P/R/F1, mean over seeds)
  stats_tests.json              -> paired t-test + McNemar (attention vs. no attention)
  baselines.csv                 -> Table 5 (TF-IDF baselines)
  error_examples.csv            -> candidates for Table 10 (misclassification examples)
  fig2_learning_curves.png      -> Figure 2 (300 dpi)
  fig3_cm_attention.png         -> Figure 3 (300 dpi)
  fig4_cm_classweight.png       -> Figure 4 (300 dpi)
  model_summary.txt             -> number of parameters

IMPORTANT: keep the preprocessing identical to the original experiment.
If your original notebook differs from the functions below (e.g. duplicate
definition, GloVe file, OOV handling), edit them here first so the new runs
are comparable with the numbers already in the manuscript.
"""

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
# !pip -q install kaggle nltk
# Upload the Kaggle file "Combined Data.csv" and GloVe (glove.6B.300d.txt or
# glove.840B.300d.txt) to Colab or mount Google Drive, then set the paths:
DATA_PATH = "/content/Combined Data.csv"
GLOVE_PATH = "/content/glove.6B.300d.txt"      # <- use the SAME GloVe file as the original run
OUT_DIR = "/content/jaic_revision_outputs"

SPLIT_SEED = 42                 # fixed split for all runs
SEEDS = [42, 123, 2024, 3407, 7]  # model-initialisation seeds (report these in the paper)
CONFIGS = ["att", "noatt", "att_cw", "att_ros", "att_focal"]

MAX_WORDS, MAX_LEN, EMB_DIM = 20000, 250, 300
LSTM_UNITS, DENSE_UNITS, DROPOUT = 128, 128, 0.2
LR, BATCH, EPOCHS = 0.00048, 128, 30
LABEL_SMOOTH = 0.05
FOCAL_GAMMA = 2.0

import os, re, json, random
import numpy as np
import pandas as pd
os.makedirs(OUT_DIR, exist_ok=True)

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             f1_score, confusion_matrix)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Load, clean, preprocess  (Section 2.2-2.3)
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
raw_counts = df["status"].value_counts()
n_raw = len(df)
n_missing = int(df["statement"].isna().sum())
n_dup = int(df.duplicated().sum())

df = df.dropna(subset=["statement", "status"]).drop_duplicates().reset_index(drop=True)
clean_counts = df["status"].value_counts()
n_clean = len(df)

STOP = set(stopwords.words("english"))
LEM = WordNetLemmatizer()

def preprocess(text):
    t = str(text).lower()                                   # 1 case folding
    t = re.sub(r"http\S+|www\.\S+", " ", t)                 # 2 URL removal
    t = re.sub(r"@\w+", " ", t)                             # 3 mention removal
    t = re.sub(r"<.*?>", " ", t)                            # 4 HTML removal
    t = re.sub(r"[^a-z\s]", " ", t)                         # 5 symbols & numbers
    toks = [w for w in t.split() if w not in STOP]          # 6 stopwords (NLTK)
    toks = [LEM.lemmatize(w) for w in toks]                 # 7 lemmatization
    return " ".join(toks)

df["clean"] = df["statement"].apply(preprocess)
df = df[df["clean"].str.strip() != ""].reset_index(drop=True)
final_counts = df["status"].value_counts()
n_final = len(df)

lengths = df["clean"].str.split().str.len()
dist = pd.DataFrame({"raw": raw_counts, "after_cleaning": clean_counts,
                     "final": final_counts})
dist["final_pct"] = (dist["final"] / n_final * 100).round(2)
dist.loc["TOTAL"] = [n_raw, n_clean, n_final, 100.0]
dist.to_csv(f"{OUT_DIR}/class_distribution.csv")
print(dist)
print(f"missing={n_missing} duplicates={n_dup} clean={n_clean} final={n_final}")
print(f"mean length={lengths.mean():.2f}  >{MAX_LEN} words={(lengths>MAX_LEN).mean()*100:.2f}%")

# ---------------------------------------------------------------------------
# 2. Split 80:10:10 + leakage audit  (Section 2.4)
# ---------------------------------------------------------------------------
classes = sorted(df["status"].unique())
cls2id = {c: i for i, c in enumerate(classes)}
y_all = df["status"].map(cls2id).values

idx = np.arange(len(df))
tr_idx, tmp_idx = train_test_split(idx, test_size=0.2, stratify=y_all, random_state=SPLIT_SEED)
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.5, stratify=y_all[tmp_idx], random_state=SPLIT_SEED)
tr, va, te = df.iloc[tr_idx], df.iloc[va_idx], df.iloc[te_idx]
y_tr, y_va, y_te = y_all[tr_idx], y_all[va_idx], y_all[te_idx]

s_tr, s_va, s_te = set(tr["clean"]), set(va["clean"]), set(te["clean"])
audit = {
    "train": len(tr), "val": len(va), "test": len(te),
    "test_texts_also_in_train_after_preprocessing": int(te["clean"].isin(s_tr).sum()),
    "val_texts_also_in_train_after_preprocessing": int(va["clean"].isin(s_tr).sum()),
    "test_support_per_class": te["status"].value_counts().to_dict(),
}
json.dump(audit, open(f"{OUT_DIR}/split_audit.json", "w"), indent=2)
print(audit)

# ---------------------------------------------------------------------------
# 3. Tokenizer (train only) + GloVe matrix
# ---------------------------------------------------------------------------
tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tok.fit_on_texts(tr["clean"])
def seq(texts):
    return pad_sequences(tok.texts_to_sequences(texts), maxlen=MAX_LEN,
                         padding="post", truncating="post")
X_tr, X_va, X_te = seq(tr["clean"]), seq(va["clean"]), seq(te["clean"])

emb_index = {}
with open(GLOVE_PATH, encoding="utf8") as f:
    for line in f:
        parts = line.rstrip().split(" ")
        if len(parts) != EMB_DIM + 1:
            continue
        emb_index[parts[0]] = np.asarray(parts[1:], dtype="float32")
rng = np.random.default_rng(0)
emb_matrix = rng.normal(0, 0.05, (MAX_WORDS, EMB_DIM)).astype("float32")
emb_matrix[0] = 0.0
hit = 0
for w, i in tok.word_index.items():
    if i >= MAX_WORDS:
        continue
    v = emb_index.get(w)
    if v is not None:
        emb_matrix[i] = v
        hit += 1
print(f"GloVe coverage: {hit}/{MAX_WORDS - 1} = {hit / (MAX_WORDS - 1) * 100:.2f}%")

K_CLASSES = len(classes)
Y_tr = tf.keras.utils.to_categorical(y_tr, K_CLASSES)
Y_va = tf.keras.utils.to_categorical(y_va, K_CLASSES)

# ---------------------------------------------------------------------------
# 4. Model  (Section 2.5, Eq. 1-6)
# ---------------------------------------------------------------------------
class AdditiveAttention(layers.Layer):
    """e_t = v^T tanh(W h_t + b); alpha = softmax(e); c = sum_t alpha_t h_t"""
    def build(self, input_shape):
        d = int(input_shape[-1])
        self.W = self.add_weight(name="W", shape=(d, d), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(d,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(d, 1), initializer="glorot_uniform")
    def call(self, h):
        e = tf.tensordot(tf.tanh(tf.tensordot(h, self.W, axes=1) + self.b), self.v, axes=1)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(a * h, axis=1)

def build_model(attention=True):
    inp = layers.Input(shape=(MAX_LEN,))
    x = layers.Embedding(MAX_WORDS, EMB_DIM, weights=[emb_matrix], trainable=True)(inp)
    h = layers.Bidirectional(layers.LSTM(LSTM_UNITS, return_sequences=True))(x)
    feats = [layers.GlobalMaxPooling1D()(h), layers.GlobalAveragePooling1D()(h)]
    if attention:
        feats = [AdditiveAttention()(h)] + feats
    z = layers.Concatenate()(feats)
    z = layers.Dense(DENSE_UNITS, activation="relu")(z)
    z = layers.Dropout(DROPOUT)(z)
    out = layers.Dense(K_CLASSES, activation="softmax")(z)
    return models.Model(inp, out)

def focal_loss(gamma=FOCAL_GAMMA, alpha=None):
    alpha = None if alpha is None else tf.constant(alpha, dtype=tf.float32)
    def loss(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        w = K.pow(1.0 - y_pred, gamma)
        if alpha is not None:
            w = w * alpha
        return K.sum(w * ce, axis=-1)
    return loss

counts_tr = np.bincount(y_tr, minlength=K_CLASSES)
class_weight = {c: len(y_tr) / (K_CLASSES * counts_tr[c]) for c in range(K_CLASSES)}  # Eq. 7
print("class weights:", {classes[c]: round(w, 3) for c, w in class_weight.items()})

def oversample(X, Y, y, seed):
    r = np.random.default_rng(seed)
    target = counts_tr.max()
    keep = []
    for c in range(K_CLASSES):
        ids = np.where(y == c)[0]
        extra = r.choice(ids, target - len(ids), replace=True) if len(ids) < target else []
        keep.append(np.concatenate([ids, extra]).astype(int))
    keep = r.permutation(np.concatenate(keep))
    return X[keep], Y[keep]

def set_seed(s):
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

def run(config, seed):
    set_seed(seed)
    model = build_model(attention=(config != "noatt"))
    if config == "att_focal":
        loss = focal_loss()
    else:
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTH)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=loss, metrics=["accuracy"])
    Xt, Yt = (oversample(X_tr, Y_tr, y_tr, seed) if config == "att_ros" else (X_tr, Y_tr))
    cbs = [callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
           callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=3, verbose=0)]
    hist = model.fit(Xt, Yt, validation_data=(X_va, Y_va), epochs=EPOCHS, batch_size=BATCH,
                     class_weight=(class_weight if config == "att_cw" else None),
                     callbacks=cbs, verbose=2)
    pred = model.predict(X_te, batch_size=512).argmax(1)
    return model, hist.history, pred

def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred) * 100, "macro_precision": p * 100,
            "macro_recall": r * 100, "macro_f1": f * 100,
            "weighted_f1": f1_score(y_true, y_pred, average="weighted") * 100}

# ---------------------------------------------------------------------------
# 5. Run all configurations x seeds
# ---------------------------------------------------------------------------
rows, per_class, preds, histories = [], [], {}, {}
for cfg in CONFIGS:
    for s in SEEDS:
        print(f"===== {cfg} seed={s}")
        model, hist, pred = run(cfg, s)
        if cfg == "att" and s == SEEDS[0]:
            with open(f"{OUT_DIR}/model_summary.txt", "w") as fh:
                model.summary(print_fn=lambda x: fh.write(x + "\n"))
        m = metrics(y_te, pred); m.update(config=cfg, seed=s, epochs_run=len(hist["loss"]),
                                         best_epoch=int(np.argmax(hist["val_accuracy"]) + 1))
        rows.append(m)
        p, r, f, sup = precision_recall_fscore_support(y_te, pred, labels=range(K_CLASSES), zero_division=0)
        for c in range(K_CLASSES):
            per_class.append(dict(config=cfg, seed=s, cls=classes[c], precision=p[c] * 100,
                                  recall=r[c] * 100, f1=f[c] * 100, support=int(sup[c])))
        preds[(cfg, s)] = pred; histories[(cfg, s)] = hist
        np.save(f"{OUT_DIR}/pred_{cfg}_{s}.npy", pred)
        pd.DataFrame(rows).to_csv(f"{OUT_DIR}/runs.csv", index=False)
        tf.keras.backend.clear_session()

runs = pd.DataFrame(rows)
cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
summ = runs.groupby("config")[cols].agg(["mean", "std"]).round(2)
summ.to_csv(f"{OUT_DIR}/summary_mean_sd.csv"); print(summ)
pc = pd.DataFrame(per_class).groupby(["config", "cls"])[["precision", "recall", "f1"]].agg(["mean", "std"]).round(2)
pc.to_csv(f"{OUT_DIR}/per_class_mean.csv")

# ---------------------------------------------------------------------------
# 6. Statistical tests  (Section 2.8)
# ---------------------------------------------------------------------------
def mcnemar(y, a, b):
    a_ok, b_ok = (a == y), (b == y)
    n01 = int(np.sum(a_ok & ~b_ok)); n10 = int(np.sum(~a_ok & b_ok))
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
    return {"att_correct_noatt_wrong": n01, "att_wrong_noatt_correct": n10, "p_exact": p}

tests = {}
for other in ["noatt", "att_cw", "att_ros", "att_focal"]:
    a = runs[runs.config == "att"].sort_values("seed")["macro_f1"].values
    b = runs[runs.config == other].sort_values("seed")["macro_f1"].values
    t = stats.ttest_rel(a, b)
    tests[f"att_vs_{other}"] = {"mean_diff_macro_f1": float(np.mean(a - b)),
                                "paired_t": float(t.statistic), "p_value": float(t.pvalue),
                                "mcnemar_seed_" + str(SEEDS[0]): mcnemar(y_te, preds[("att", SEEDS[0])], preds[(other, SEEDS[0])])}
json.dump(tests, open(f"{OUT_DIR}/stats_tests.json", "w"), indent=2); print(json.dumps(tests, indent=2))

# ---------------------------------------------------------------------------
# 7. TF-IDF baselines  (Section 2.7)  -- use the same settings as the original run
# ---------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=MAX_WORDS)
T_tr = tfidf.fit_transform(tr["clean"]); T_te = tfidf.transform(te["clean"])
base = []
for name, clf in [("TF-IDF + SVM", LinearSVC(C=1.0, random_state=SPLIT_SEED)),
                  ("TF-IDF + Logistic Regression", LogisticRegression(C=1.0, max_iter=1000)),
                  ("TF-IDF + Multinomial NB", MultinomialNB(alpha=1.0))]:
    clf.fit(T_tr, y_tr); m = metrics(y_te, clf.predict(T_te)); m["model"] = name; base.append(m)
pd.DataFrame(base).round(2).to_csv(f"{OUT_DIR}/baselines.csv", index=False); print(pd.DataFrame(base).round(2))

# ---------------------------------------------------------------------------
# 8. Error examples  (Section 3.4) - read them, paraphrase, never quote verbatim
# ---------------------------------------------------------------------------
pred_ref = preds[("att", SEEDS[0])]
pairs = [("Depression", "Suicidal"), ("Suicidal", "Depression"), ("Suicidal", "Normal"),
         ("Personality disorder", "Depression"), ("Personality disorder", "Normal"),
         ("Stress", "Anxiety"), ("Stress", "Normal")]
ex = []
for t_, p_ in pairs:
    if t_ not in cls2id or p_ not in cls2id:
        continue
    ids = np.where((y_te == cls2id[t_]) & (pred_ref == cls2id[p_]))[0]
    for i in ids[:8]:
        ex.append(dict(true=t_, predicted=p_, n_errors_of_this_type=len(ids),
                       original=te.iloc[i]["statement"][:400], preprocessed=te.iloc[i]["clean"][:300]))
pd.DataFrame(ex).to_csv(f"{OUT_DIR}/error_examples.csv", index=False)

# ---------------------------------------------------------------------------
# 9. Figures at 300 dpi
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
import seaborn as sns
h = histories[("att", SEEDS[0])]
ep = np.arange(1, len(h["loss"]) + 1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(ep, h["accuracy"], "-o", ms=3, label="Training"); ax[0].plot(ep, h["val_accuracy"], "-s", ms=3, label="Validation")
ax[0].set(xlabel="Epoch", ylabel="Accuracy", title="(a) Accuracy"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ep, h["loss"], "-o", ms=3, label="Training"); ax[1].plot(ep, h["val_loss"], "-s", ms=3, label="Validation")
ax[1].set(xlabel="Epoch", ylabel="Loss", title="(b) Loss"); ax[1].legend(); ax[1].grid(alpha=.3)
for a in ax: a.set_xticks(ep)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig2_learning_curves.png", dpi=300); plt.close()

def plot_cm(pred, path, title):
    cm = confusion_matrix(y_te, pred, normalize="true")
    plt.figure(figsize=(7, 5.6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "Proportion of true class"})
    plt.xlabel("Predicted label"); plt.ylabel("True label"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.close()
plot_cm(preds[("att", SEEDS[0])], f"{OUT_DIR}/fig3_cm_attention.png", "BiLSTM + attention")
plot_cm(preds[("att_cw", SEEDS[0])], f"{OUT_DIR}/fig4_cm_classweight.png", "BiLSTM + attention + class weighting")
print("Done. Outputs in", OUT_DIR)
