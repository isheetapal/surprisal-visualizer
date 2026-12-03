"""
Token Surprisal & Readability Visualizer
========================================

A single-file Streamlit app that runs GPT-2 over a paragraph, computes the
surprisal (-log2 P) of every token, merges BPE sub-tokens into whole words,
and paints the text on a blue (predictable) -> red (unexpected) gradient.

Run:
    pip install "streamlit>=1.35" transformers torch plotly pandas numpy
    streamlit run app.py
"""

from __future__ import annotations

import html
import math
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
MODEL_NAME = "gpt2"
MAX_TOKENS = 1023  # GPT-2 context is 1024; one slot goes to the BOS token
TOP_K_RAW = 50  # raw next-token candidates pulled before merging into words
TOP_N_ALTS = 5  # alternatives shown in the chart
LN2 = math.log(2)

SAMPLES = {
    "Garden-path sentences": (
        "The old man the boat. The horse raced past the barn fell. "
        "While the man hunted the deer ran into the woods. "
        "The complex houses married and single soldiers and their families."
    ),
    "Academic abstract": (
        "We investigate whether word-level surprisal estimated by autoregressive "
        "language models predicts human reading times across genres. Using an "
        "eye-tracking corpus of 2,400 sentences, we fit mixed-effects regressions "
        "with surprisal, word length, and frequency as predictors. Surprisal "
        "explains significant variance in first-pass gaze duration beyond lexical "
        "frequency, although the effect attenuates for highly technical prose. "
        "These results suggest that probabilistic expectation is a robust, though "
        "domain-sensitive, component of incremental sentence comprehension."
    ),
    "Simple narrative": (
        "Maya woke up early on Saturday. She put on her shoes and walked to the "
        "park with her dog. The sun was warm and the grass was wet. Her dog "
        "chased a red ball across the field. After an hour, they walked home "
        "and ate pancakes for breakfast."
    ),
}
CUSTOM = "Custom (paste your own)"

# Diverging cool -> warm ramp (ColorBrewer RdYlBu endpoints, lightened so
# black text stays readable across most of the range).
COLOR_STOPS = [
    (0.00, (49, 104, 180)),
    (0.25, (145, 191, 219)),
    (0.50, (255, 255, 191)),
    (0.75, (252, 141, 89)),
    (1.00, (200, 30, 40)),
]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading GPT-2 (first run downloads ~500 MB)…")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)  # fast tokenizer -> offsets
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


@st.cache_data(show_spinner="Scoring tokens…", max_entries=32)
def analyze(text: str) -> dict:
    """Score every token in `text`, then merge tokens into whitespace-delimited words.

    Returns plain Python structures so the result is cacheable.
    """
    tokenizer, model = load_model()

    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    truncated = len(ids) > MAX_TOKENS
    ids, offsets = ids[:MAX_TOKENS], offsets[:MAX_TOKENS]
    if not ids:
        return {"words": [], "tokens": [], "truncated": False}

    # Prepend <|endoftext|> so the very first real token also gets a prediction.
    input_ids = torch.tensor([[tokenizer.bos_token_id] + ids])
    with torch.no_grad():
        logits = model(input_ids).logits[0, :-1].float()  # row i predicts ids[i]
    logprobs = torch.log_softmax(logits, dim=-1)

    target = torch.tensor(ids)
    tok_logp = logprobs[torch.arange(len(ids)), target]
    tok_surprisal = (-tok_logp / LN2).tolist()  # natural log -> bits

    tokens = [
        {
            "id": tid,
            "text": text[s:e],
            "start": s,
            "end": e,
            "surprisal": tok_surprisal[i],
            "prob": math.exp(tok_logp[i].item()),
        }
        for i, (tid, (s, e)) in enumerate(zip(ids, offsets))
    ]

    # ---- Map tokens onto whitespace-delimited words ----------------------- #
    word_matches = list(re.finditer(r"\S+", text))
    char_to_word = np.full(len(text), -1, dtype=int)
    for wi, m in enumerate(word_matches):
        char_to_word[m.start() : m.end()] = wi

    word_tokens: dict[int, list[int]] = {}
    word_first_pos: dict[int, int] = {}
    pending_ws: list[int] = []  # whitespace-only tokens (e.g. "\n\n") wait for the next word
    for ti, tok in enumerate(tokens):
        hits = char_to_word[tok["start"] : tok["end"]]
        hits = hits[hits >= 0]
        if hits.size == 0:
            pending_ws.append(ti)
            continue
        wi = int(hits[0])
        word_tokens.setdefault(wi, []).extend(pending_ws)
        word_tokens[wi].append(ti)
        word_first_pos.setdefault(wi, ti)  # first token that actually touches the word
        pending_ws = []
    if pending_ws and word_tokens:  # trailing whitespace -> last word
        word_tokens[max(word_tokens)].extend(pending_ws)

    words = []
    for wi in sorted(word_tokens):  # words cut off by truncation are skipped
        m = word_matches[wi]
        tis = word_tokens[wi]
        first = word_first_pos[wi]
        alts = _top_alternatives(tokenizer, logprobs[first])
        words.append(
            {
                "text": m.group(),
                "start": m.start(),
                "end": m.end(),
                "surprisal": float(sum(tokens[t]["surprisal"] for t in tis)),
                "token_idx": tis,
                "first_pos": first,
                "first_token": tokens[first]["text"].strip(),
                "first_prob": tokens[first]["prob"],
                "alternatives": alts,
            }
        )

    return {"words": words, "tokens": tokens, "truncated": truncated}


def _top_alternatives(tokenizer, logprob_row: torch.Tensor) -> list[tuple[str, float]]:
    """Top next-token candidates at one position, merged by surface form.

    GPT-2 has separate entries for "the" and " the"; once stripped, these are
    the same word to a reader, so their probabilities are summed.
    """
    probs, idxs = torch.topk(logprob_row.exp(), TOP_K_RAW)
    merged: dict[str, float] = {}
    for p, i in zip(probs.tolist(), idxs.tolist()):
        s = tokenizer.decode([i]).strip()
        if not s or "�" in s:  # skip pure whitespace and partial UTF-8 bytes
            continue
        merged[s] = merged.get(s, 0.0) + p
    return sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:TOP_N_ALTS]


# --------------------------------------------------------------------------- #
# Readability
# --------------------------------------------------------------------------- #
def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)  # silent endings
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def flesch_kincaid_grade(text: str) -> float | None:
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    if not words:
        return None
    sentences = max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
    syllables = sum(count_syllables(w) for w in words)
    return 0.39 * (len(words) / sentences) + 11.8 * (syllables / len(words)) - 15.59


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def ramp(t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(COLOR_STOPS, COLOR_STOPS[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
    return COLOR_STOPS[-1][1]


def text_color_for(rgb: tuple[int, int, int]) -> str:
    r, g, b = (c / 255 for c in rgb)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111" if lum > 0.45 else "#fff"


def esc_ws(s: str) -> str:
    return html.escape(s).replace("\n", "<br>")


def render_highlighted(text: str, words: list[dict], vmax: float, selected: int | None) -> str:
    parts, cursor = [], 0
    for i, w in enumerate(words):
        parts.append(esc_ws(text[cursor : w["start"]]))
        rgb = ramp(w["surprisal"] / vmax if vmax > 0 else 0.0)
        outline = "outline:2px solid #111;outline-offset:1px;" if i == selected else ""
        tip = f'#{i} · {w["surprisal"]:.2f} bits · {len(w["token_idx"])} token(s)'
        parts.append(
            f'<span title="{html.escape(tip)}" style="background:rgb{rgb};'
            f"color:{text_color_for(rgb)};padding:2px 3px;border-radius:4px;{outline}\">"
            f'{html.escape(w["text"])}</span>'
        )
        cursor = w["end"]
    parts.append(esc_ws(text[cursor:]))
    return (
        '<div style="line-height:2.1;font-size:1.08rem;padding:1rem 1.1rem;'
        'border:1px solid rgba(128,128,128,.3);border-radius:8px;">'
        + "".join(parts)
        + "</div>"
    )


def render_legend(vmax: float) -> str:
    stops = ", ".join(f"rgb{c} {int(t * 100)}%" for t, c in COLOR_STOPS)
    return (
        '<div style="display:flex;align-items:center;gap:.6rem;font-size:.85rem;margin:.4rem 0 1rem;">'
        "<span>predictable · 0 bits</span>"
        f'<div style="flex:1;height:12px;border-radius:6px;background:linear-gradient(90deg,{stops});"></div>'
        f"<span>unexpected · ≥ {vmax:.1f} bits</span></div>"
    )


def alternatives_chart(word: dict) -> go.Figure:
    alts = word["alternatives"]
    labels = [a for a, _ in alts][::-1]
    probs = [p for _, p in alts][::-1]
    actual = word["first_token"]
    colors = ["#c81e28" if lab == actual else "#3168b4" for lab in labels]
    fig = go.Figure(
        go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1%}" for p in probs],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=40, t=10, b=30),
        xaxis=dict(title="Model probability", tickformat=".0%", range=[0, max(probs + [0.01]) * 1.25]),
        yaxis=dict(title=None),
    )
    return fig


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Token Surprisal & Readability Visualizer", layout="wide")
st.title("Token Surprisal & Readability Visualizer")
st.caption(
    "GPT-2 reads your text left to right. Each word's colour shows how surprised the model was "
    "to see it: surprisal = −log₂ P(word | everything before it), summed over the word's BPE tokens."
)

if "text" not in st.session_state:
    st.session_state.text = next(iter(SAMPLES.values()))


def _load_sample():
    choice = st.session_state.sample_choice
    if choice in SAMPLES:
        st.session_state.text = SAMPLES[choice]


with st.sidebar:
    st.header("Input")
    st.selectbox("Sample text", [*SAMPLES, CUSTOM], key="sample_choice", on_change=_load_sample)
    st.header("Colour scale")
    scale_mode = st.radio(
        "Map surprisal to colour",
        ["Relative to this text", "Fixed range"],
        help="Relative: red = this text's 95th-percentile word. Fixed: compare different texts on one scale.",
    )
    fixed_max = st.slider("Fixed max (bits)", 5.0, 40.0, 20.0, 1.0, disabled=scale_mode != "Fixed range")

st.text_area("Text to analyze", key="text", height=150)
text = st.session_state.text

if not text.strip():
    st.info("Paste a paragraph or pick a sample from the sidebar.")
    st.stop()

load_model()
result = analyze(text)
words = result["words"]
if not words:
    st.warning("No words found in the input.")
    st.stop()
if result["truncated"]:
    st.warning(f"Text exceeds GPT-2's context window; only the first {MAX_TOKENS} tokens were scored.")

surprisals = np.array([w["surprisal"] for w in words])
peak_idx = int(surprisals.argmax())

# Reset the selection whenever the text changes (default to the peak word).
text_key = str(hash(text))
if st.session_state.get("_text_key") != text_key:
    st.session_state._text_key = text_key
    st.session_state.word_idx = peak_idx

# ---- Metrics bar ---------------------------------------------------------- #
fk = flesch_kincaid_grade(text)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Flesch-Kincaid grade", f"{fk:.1f}" if fk is not None else "–",
          help="0.39·(words/sentence) + 11.8·(syllables/word) − 15.59. Noisy on very short texts.")
c2.metric("Mean word surprisal", f"{surprisals.mean():.2f} bits")
c3.metric("Peak surprisal", f"{surprisals.max():.2f} bits")
c3.caption(f"on “{words[peak_idx]['text']}” (word #{peak_idx})")
c4.metric("Words / tokens", f"{len(words)} / {len(result['tokens'])}")

# ---- Highlighted text ----------------------------------------------------- #
vmax = float(np.percentile(surprisals, 95)) if scale_mode == "Relative to this text" else fixed_max
vmax = max(vmax, 1e-6)
selected = st.session_state.get("word_idx", peak_idx)
st.markdown(render_highlighted(text, words, vmax, selected), unsafe_allow_html=True)
st.markdown(render_legend(vmax), unsafe_allow_html=True)
st.caption("Hover a word for its exact surprisal. The outlined word is the one selected below.")

# ---- Word inspector ------------------------------------------------------- #
left, right = st.columns([1.1, 1])

with left:
    st.subheader("Words")
    df = pd.DataFrame(
        {
            "#": range(len(words)),
            "word": [w["text"] for w in words],
            "surprisal (bits)": surprisals.round(2),
            "BPE tokens": [" | ".join(repr(result["tokens"][t]["text"]) for t in w["token_idx"]) for w in words],
        }
    )
    table_key = f"word_table_{text_key}"

    def _on_table_select():
        rows = st.session_state[table_key].selection.rows
        if rows:
            st.session_state.word_idx = int(rows[0])

    st.dataframe(
        df,
        key=table_key,
        on_select=_on_table_select,
        selection_mode="single-row",
        hide_index=True,
        height=360,
        column_config={
            "surprisal (bits)": st.column_config.ProgressColumn(
                "surprisal (bits)", format="%.2f", min_value=0.0, max_value=float(surprisals.max())
            )
        },
    )
    st.caption("Click a row to inspect it, or use the dropdown on the right.")

with right:
    st.subheader("What else could have come here?")
    idx = st.selectbox(
        "Selected word",
        options=list(range(len(words))),
        key="word_idx",
        format_func=lambda i: f"#{i} · {words[i]['text']} · {words[i]['surprisal']:.1f} bits",
    )
    w = words[idx]
    st.plotly_chart(alternatives_chart(w))

    in_top = any(a == w["first_token"] for a, _ in w["alternatives"])
    st.markdown(
        f"Actual continuation: **{html.escape(w['first_token'])}** with P = **{w['first_prob']:.2%}** "
        f"({-math.log2(max(w['first_prob'], 1e-300)):.2f} bits for this token)"
        + (", highlighted in red above." if in_top else ", not in the model's top 5.")
    )
    if len(w["token_idx"]) > 1:
        st.caption(
            "This word spans several BPE tokens. The chart shows candidates for its first token; "
            "the word's total surprisal adds the remaining tokens:"
        )
        st.table(
            pd.DataFrame(
                {
                    "token": [repr(result["tokens"][t]["text"]) for t in w["token_idx"]],
                    "surprisal (bits)": [round(result["tokens"][t]["surprisal"], 2) for t in w["token_idx"]],
                }
            )
        )
