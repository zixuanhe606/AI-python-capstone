"""
Sentiment Analyzer - Three-Model Comparison
Capstone Project by Zixuan He

A Streamlit web application that compares three sentiment-analysis
models on the same input:
  Model A - DistilBERT-SST2  (pre-trained, ~250 MB, 2 classes)
  Model B - Twitter-RoBERTa  (pre-trained, ~500 MB, 3 classes)
  Model C - My MLP           (trained-from-scratch, ~1 MB, 2 classes)

Model C is trained by train.py using the five-step PyTorch skeleton
taught in class:
    forward -> loss -> zero_grad -> backward -> step
"""

import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import pipeline


# ---------- Page configuration ----------
st.set_page_config(
    page_title="Sentiment Analyzer - 3-Model Comparison",
    layout="wide",
)


# ---------- Model metadata ----------
MODEL_A_ID = "distilbert-base-uncased-finetuned-sst-2-english"
MODEL_A_NAME = "DistilBERT-SST2"

MODEL_B_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_B_NAME = "Twitter-RoBERTa"

MODEL_C_NAME = "My MLP (from scratch)"
MODEL_C_WEIGHTS = Path(__file__).parent / "my_model.pt"
MODEL_C_VECTORIZER = Path(__file__).parent / "tfidf_vectorizer.pkl"


# ---------- Cached HF model loaders ----------
@st.cache_resource(show_spinner=f"Loading {MODEL_A_NAME} (~250 MB)...")
def load_model_a():
    return pipeline(task="sentiment-analysis", model=MODEL_A_ID, top_k=None)


@st.cache_resource(show_spinner=f"Loading {MODEL_B_NAME} (~500 MB)...")
def load_model_b():
    return pipeline(task="sentiment-analysis", model=MODEL_B_ID, top_k=None)


# ---------- Custom MLP (must match train.py exactly) ----------
class SentimentMLP(nn.Module):
    def __init__(self, input_dim=2000, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


@st.cache_resource(show_spinner=f"Loading {MODEL_C_NAME}...")
def load_model_c():
    """Return (model, vectorizer) or None if the user hasn't run train.py yet."""
    if not (MODEL_C_WEIGHTS.exists() and MODEL_C_VECTORIZER.exists()):
        return None
    ckpt = torch.load(MODEL_C_WEIGHTS, map_location="cpu", weights_only=False)
    model = SentimentMLP(input_dim=ckpt["input_dim"], hidden_dim=ckpt["hidden_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with open(MODEL_C_VECTORIZER, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


# ---------- Inference helpers ----------
def normalise_label(label):
    return label.upper()


def predict_hf(hf_model, text):
    """Run a Hugging Face pipeline. Returns (label, score, scores_dict, ms)."""
    start = time.time()
    raw = hf_model(text)
    elapsed_ms = (time.time() - start) * 1000

    items = raw[0] if (isinstance(raw, list) and raw and isinstance(raw[0], list)) else raw
    scores = {normalise_label(item["label"]): float(item["score"]) for item in items}
    top_label = max(scores, key=scores.get)
    return top_label, scores[top_label], scores, elapsed_ms


def predict_my_model(bundle, text):
    """Run the trained MLP. Returns (label, score, scores_dict, ms) or None."""
    if bundle is None:
        return None
    model, vectorizer = bundle

    start = time.time()
    x = vectorizer.transform([text]).toarray().astype(np.float32)
    x_t = torch.from_numpy(x)
    with torch.no_grad():
        p_pos = float(model(x_t).item())
    elapsed_ms = (time.time() - start) * 1000

    p_neg = 1.0 - p_pos
    if p_pos >= 0.5:
        label, top = "POSITIVE", p_pos
    else:
        label, top = "NEGATIVE", p_neg
    scores = {"POSITIVE": p_pos, "NEGATIVE": p_neg}
    return label, top, scores, elapsed_ms


def render_result_column(name, sub, result, missing_msg=None):
    """Render one of the three result columns."""
    st.markdown(f"### {name}")
    st.caption(sub)
    if result is None:
        st.info(missing_msg or "Result unavailable.")
        return
    label, score, scores, ms = result
    m1, m2 = st.columns(2)
    m1.metric("Label", label)
    m2.metric("Confidence", f"{score * 100:.2f}%")
    st.caption(f"Inference time: {ms:.1f} ms")
    df = pd.DataFrame(
        {"Probability": list(scores.values())},
        index=list(scores.keys()),
    )
    st.bar_chart(df)


# ---------- Session state ----------
if "history" not in st.session_state:
    st.session_state.history = []


# ==================================================================
# HEADER
# ==================================================================
st.title("Sentiment Analyzer - 3-Model Comparison")
st.markdown(
    "**Capstone Project by Zixuan He** &nbsp;|&nbsp; "
    "Streamlit + Hugging Face Transformers + custom-trained PyTorch model"
)
st.markdown(
    "Type any English sentence and three different sentiment models will "
    "predict its sentiment side-by-side: two pre-trained Transformers from "
    "Hugging Face and one small multilayer perceptron that I trained from "
    "scratch using the five-step PyTorch skeleton taught in class. The "
    "comparison shows how training data scale and architecture decide "
    "capability, and exposes a real limitation of single-model sentiment "
    "analysis on sarcasm and ambiguous text."
)
st.divider()


# ==================================================================
# SIDEBAR (kept lightweight)
# ==================================================================
with st.sidebar:
    st.header("Try an example")
    example_choice = st.selectbox(
        "Pick a sample sentence",
        (
            "-- select --",
            "I absolutely loved this movie, it was wonderful!",
            "The service was terrible and the food was cold.",
            "It is what it is, nothing special.",
            "Oh great, another Monday morning meeting.",
            "Wow, what a wonderful service, I only waited two hours.",
            "Yeah right, this is exactly what I needed today.",
        ),
    )

    st.header("History")
    if st.button("Clear history"):
        st.session_state.history = []
        st.success("History cleared.")

    st.divider()
    st.caption(
        "Detailed model descriptions, course connections, and known "
        "limitations are available at the bottom of the page."
    )


# ==================================================================
# INPUT
# ==================================================================
default_text = "" if example_choice == "-- select --" else example_choice
user_text = st.text_area(
    "Enter text to analyze:",
    value=default_text,
    height=120,
    placeholder="Try a sarcastic sentence, e.g. 'Oh great, another Monday.'",
)
analyze_clicked = st.button("Analyze with all three models", type="primary")


# ==================================================================
# INFERENCE + RESULTS
# ==================================================================
if analyze_clicked:
    text = user_text.strip()
    if not text:
        st.warning("Please type some text first.")
    else:
        # Load all three (cached after first call)
        model_a = load_model_a()
        model_b = load_model_b()
        bundle_c = load_model_c()

        result_a = predict_hf(model_a, text)
        result_b = predict_hf(model_b, text)
        result_c = predict_my_model(bundle_c, text)

        st.subheader("Results")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            render_result_column(
                f"Model A - {MODEL_A_NAME}",
                "Pre-trained - 66 M params - 2 classes",
                result_a,
            )
        with col_b:
            render_result_column(
                f"Model B - {MODEL_B_NAME}",
                "Pre-trained - 125 M params - 3 classes",
                result_b,
            )
        with col_c:
            render_result_column(
                f"Model C - {MODEL_C_NAME}",
                "My model - 130 K params - 2 classes",
                result_c,
                missing_msg=(
                    "Trained model not found. "
                    "Run `python train.py` once to create "
                    "`my_model.pt` and `tfidf_vectorizer.pkl`, then refresh."
                ),
            )

        # Verdict
        st.divider()
        labels = [r[0] for r in (result_a, result_b, result_c) if r is not None]
        if len(set(labels)) == 1:
            st.success(
                f"All available models agree: **{labels[0]}**. "
                "When a tiny from-scratch MLP, a pre-trained DistilBERT, and "
                "a Twitter-tuned RoBERTa converge, the prediction is highly "
                "trustworthy."
            )
        else:
            verdict_msg = "Models disagree - "
            verdict_msg += " | ".join(
                [
                    f"**{name}: {r[0]}**"
                    for name, r in zip(
                        [MODEL_A_NAME, MODEL_B_NAME, MODEL_C_NAME],
                        (result_a, result_b, result_c),
                    )
                    if r is not None
                ]
            )
            verdict_msg += (
                ". Disagreement often signals sarcasm or ambiguity. "
                "See the detailed discussion of model limitations below."
            )
            st.warning(verdict_msg)

        # Save to history
        history_row = {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Text": text if len(text) <= 50 else text[:47] + "...",
            MODEL_A_NAME: f"{result_a[0]} ({result_a[1] * 100:.0f}%)",
            MODEL_B_NAME: f"{result_b[0]} ({result_b[1] * 100:.0f}%)",
            MODEL_C_NAME: (
                f"{result_c[0]} ({result_c[1] * 100:.0f}%)"
                if result_c is not None
                else "(not trained)"
            ),
            "All agree?": "Yes" if len(set(labels)) == 1 else "No",
        }
        st.session_state.history.append(history_row)


# ==================================================================
# HISTORY
# ==================================================================
if st.session_state.history:
    st.divider()
    st.subheader("History (this session)")
    history_df = pd.DataFrame(st.session_state.history[::-1])  # newest first
    st.dataframe(history_df, use_container_width=True, hide_index=True)


# ==================================================================
# DETAILED PROJECT INFORMATION (bottom of page)
# ==================================================================
st.divider()
st.divider()
st.header("About this project")

st.markdown(
    "This page describes the design of the application, the three models "
    "it compares, the connection to the course material, and the known "
    "limitations of each model. The intent is to be transparent about "
    "what the application is doing and why predictions sometimes disagree."
)


# ---- 1. Side-by-side comparison table ----
st.subheader("1. The three models at a glance")

comparison = pd.DataFrame(
    {
        "Model A: DistilBERT-SST2": [
            "Pre-trained Transformer",
            "DistilBERT (distilled BERT)",
            "BookCorpus + English Wikipedia (~3.3 B words)",
            "SST-2 (67 K labelled movie-review snippets)",
            "~66 million",
            "POSITIVE / NEGATIVE",
            "WordPiece (sub-word)",
            "~250 MB",
            "Hugging Face Hub",
        ],
        "Model B: Twitter-RoBERTa": [
            "Pre-trained Transformer",
            "RoBERTa-base",
            "160 GB CommonCrawl + ~124 M tweets",
            "TweetEval sentiment (positive/neutral/negative)",
            "~125 million",
            "positive / neutral / negative",
            "Byte-Pair Encoding (sub-word)",
            "~500 MB",
            "Hugging Face Hub",
        ],
        "Model C: My MLP (from scratch)": [
            "Custom trained-from-scratch MLP",
            "TF-IDF features + 3-layer MLP",
            "None - random initialisation",
            "5,000 SST-2 sentences (sub-sample)",
            "~130 thousand",
            "POSITIVE / NEGATIVE",
            "Word/bigram TF-IDF (top 2,000)",
            "~1 MB",
            "Trained locally by train.py",
        ],
    },
    index=[
        "Type",
        "Architecture",
        "Pre-training corpus",
        "Fine-tuning / training data",
        "Parameters",
        "Output classes",
        "Tokenisation",
        "On-disk size",
        "Origin",
    ],
)
st.table(comparison)


# ---- 2. Detailed descriptions ----
st.subheader("2. Detailed model descriptions")

with st.expander(f"Model A - {MODEL_A_NAME} (click to expand)", expanded=False):
    st.markdown(
        "**DistilBERT-SST2** is a Transformer language model that was first "
        "pre-trained on a very large general-language corpus and then "
        "fine-tuned for binary sentiment classification on the Stanford "
        "Sentiment Treebank version 2 (SST-2)."
    )
    st.markdown(
        "**Pre-training stage.** DistilBERT is a *distilled* version of "
        "BERT-base: roughly 40% fewer parameters while retaining about 97% "
        "of BERT's language-understanding quality. The teacher model (BERT) "
        "was pre-trained on BookCorpus and English Wikipedia using two "
        "self-supervised objectives - masked language modelling and next "
        "sentence prediction. The student (DistilBERT) is trained to "
        "reproduce the teacher's outputs."
    )
    st.markdown(
        "**Fine-tuning stage.** The pre-trained DistilBERT is then trained "
        "on SST-2, which contains around 67,000 movie-review snippets, "
        "each labelled as positive or negative. After fine-tuning, the "
        "model outputs a probability distribution over the two classes."
    )
    st.markdown(
        "**Strengths.** Strong on movie-review-style English. High "
        "confidence on clearly positive or clearly negative text. Fast "
        "inference (compared with full BERT) due to the distillation."
    )
    st.markdown(
        "**Limitations.** Trained primarily on relatively formal language "
        "(book corpora, Wikipedia, movie reviews). It can be misled by "
        "surface positive/negative words in sarcastic sentences such as "
        "*Oh great, another Monday*."
    )

with st.expander(f"Model B - {MODEL_B_NAME} (click to expand)", expanded=False):
    st.markdown(
        "**Twitter-RoBERTa** is a RoBERTa-base Transformer that has been "
        "*domain-adapted* by continuing pre-training on a very large "
        "Twitter corpus, then fine-tuned for three-class sentiment "
        "(positive / neutral / negative)."
    )
    st.markdown(
        "**Pre-training stage.** RoBERTa was originally pre-trained on "
        "around 160 GB of text (CommonCrawl, news, books) using only the "
        "masked language modelling objective, with longer training and "
        "larger batches than BERT - hence the name *Robustly optimised "
        "BERT*. The Cardiff NLP team then continued pre-training on "
        "approximately 124 million tweets, exposing the model to slang, "
        "informal grammar, hashtags, and sarcasm."
    )
    st.markdown(
        "**Fine-tuning stage.** Trained on the TweetEval sentiment task "
        "with a balanced positive/neutral/negative label set."
    )
    st.markdown(
        "**Strengths.** Best of the three on informal or social-media "
        "style text. Often catches sarcasm and irony that DistilBERT "
        "misses, because the training distribution contains far more "
        "examples of those patterns. The third class (neutral) is useful "
        "for genuinely ambiguous input."
    )
    st.markdown(
        "**Limitations.** Tweet-style heuristics may not transfer "
        "perfectly to formal prose. The neutral class can sometimes act "
        "as a 'fallback' when confidence is low rather than a genuine "
        "neutral assessment."
    )

with st.expander(f"Model C - {MODEL_C_NAME} (click to expand)", expanded=False):
    st.markdown(
        "**My MLP** is a small multilayer perceptron that I trained from "
        "scratch on a 5,000-sentence subset of SST-2. It uses TF-IDF "
        "features rather than learned word embeddings."
    )
    st.markdown(
        "**Feature extraction.** Each input sentence is converted into a "
        "fixed-length 2,000-dimensional vector. The dimensions correspond "
        "to the 2,000 most informative unigrams and bigrams in the "
        "training corpus, weighted by Term Frequency times Inverse "
        "Document Frequency (TF-IDF). Words that are common in a single "
        "document but rare in the corpus get the highest weight."
    )
    st.markdown(
        "**Architecture.** A three-layer MLP: 2000 -> 64 -> 32 -> 1. "
        "ReLU activations between layers, a dropout layer with rate 0.3 "
        "for regularisation (Lec 22), and a final sigmoid that maps the "
        "scalar logit to a probability in [0, 1]."
    )
    st.markdown(
        "**Training.** I used the five-step PyTorch skeleton taught in "
        "class, repeated for 30 epochs over mini-batches of 64 samples, "
        "with the AdamW optimiser and binary cross-entropy loss:"
    )
    st.code(
        "y_pred = model(xb)            # 1. forward\n"
        "loss   = loss_fn(y_pred, yb)  # 2. loss\n"
        "optimizer.zero_grad()         # 3. zero gradients\n"
        "loss.backward()               # 4. back-propagation\n"
        "optimizer.step()              # 5. update weights",
        language="python",
    )
    st.markdown(
        "**Performance.** Reaches around 75-80% test accuracy in roughly "
        "30 seconds on CPU. By comparison DistilBERT-SST2 reaches around "
        "92% accuracy on the same task."
    )
    st.markdown(
        "**Strengths.** Tiny (about 1 MB on disk), extremely fast "
        "inference (sub-millisecond), and demonstrates the complete "
        "training loop from class without any black boxes."
    )
    st.markdown(
        "**Limitations.** No language understanding. TF-IDF is a "
        "*bag-of-words* representation - it ignores word order beyond "
        "bigrams, has no concept of synonymy, and cannot learn "
        "compositional meaning. The model effectively learns "
        "associations between specific words and specific sentiment "
        "labels in the training data."
    )


# ---- 3. The lesson: why three models? ----
st.subheader("3. Why compare three models?")

st.markdown(
    "A single sentiment model can be confidently wrong, especially on "
    "sarcastic or ambiguous text, and the user has no way to know. "
    "Comparing three models with very different design choices makes the "
    "uncertainty visible:"
)
st.markdown(
    "- When a small bag-of-words model, a movie-review Transformer, and "
    "a tweet Transformer all agree, the prediction is highly trustworthy "
    "(very different inductive biases converge on the same answer)."
)
st.markdown(
    "- When the three disagree, the input is probably sarcastic, "
    "ambiguous, or out of distribution for at least one of the models. "
    "The disagreement itself is information."
)
st.markdown(
    "This design also illustrates the core lesson of the course: deep "
    "learning works because of *pre-training and scale*, not because of "
    "the algorithm alone. A 130 K-parameter MLP trained on 5,000 "
    "sentences cannot match a 66 M-parameter model that was first "
    "pre-trained on Wikipedia. Putting both side-by-side makes that "
    "trade-off concrete instead of abstract."
)


# ---- 4. Limitations ----
st.subheader("4. Limitations")

st.markdown(
    "**Sarcasm is hard for every model in this app, including the large "
    "pre-trained Transformers.** On the example sentence *Wow, what a "
    "wonderful service, I only waited two hours*, **DistilBERT-SST2 and "
    "Twitter-RoBERTa both fail and predict POSITIVE** - they are misled "
    "by the strong surface words *wonderful* and *service* and do not "
    "pick up on the sarcasm. **My MLP predicts NEGATIVE on this same "
    "sentence**, which happens to be the correct answer."
)
st.markdown(
    "**However, the MLP is right for the wrong reason.** It does not "
    "understand sarcasm - it has no notion of context, word order, or "
    "irony at all. In the SST-2 movie-review training data, phrases like "
    "*waited two hours* almost always appear in negative reviews of long, "
    "boring films, so the MLP learned a *spurious correlation* between "
    "the words *wait*, *hours*, *only* and the negative label. On a "
    "different sarcastic sentence without those exact word patterns "
    "(such as *Oh great, another Monday morning meeting*) the MLP "
    "typically fails. This is the classic explainability lesson: a model "
    "can produce the right answer for entirely the wrong reason."
)
st.markdown(
    "**Disagreement is a useful flag, not a guarantee.** When the three "
    "models disagree, the input is probably sarcastic, ambiguous, or out "
    "of distribution for at least one of them - but agreement does not "
    "guarantee correctness, and disagreement does not always imply "
    "sarcasm."
)
st.markdown(
    "**Multi-sentence and longer text are out of scope.** The pre-trained "
    "models cap input length around 512 tokens. The TF-IDF MLP simply "
    "concatenates words regardless of structure. Real production "
    "sentiment systems use additional pre-processing, ensembling, and "
    "domain-specific fine-tuning."
)
st.markdown(
    "**Confidence is not calibrated.** A 99% confidence score does not "
    "literally mean the model is right 99% of the time. All three models "
    "are known to be over-confident on out-of-distribution text."
)


# ---- Footer ----
st.divider()
st.caption(
    "Capstone project by Zixuan He. "
    "Streamlit + Hugging Face Transformers + custom PyTorch model. "
    f"Pre-trained models: {MODEL_A_ID}, {MODEL_B_ID}. "
    "Custom model: TF-IDF + MLP trained from scratch on 5K SST-2 sentences "
    "using the five-step PyTorch skeleton from class."
)
