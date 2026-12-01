"""Figures. Every function here takes the saved tables (accuracy / lens / status DataFrames),
never a model, so the report figures regenerate from results/ without a GPU.
The one exception is `lens_grid`, the interactive single-prompt view.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import LANGS

LANG_COLOR = {"en": "#2a78d6", "fr": "#eb6834", "fi": "#1baf7a", "zh": "#eda100"}
LANG_NAME = {"en": "English", "fr": "French", "fi": "Finnish", "zh": "Chinese"}
BEFORE = "#9a9992"
STATUS_COLOR = {"transfer_ok": "#2a78d6", "transfer_fail": "#eb6834"}
INK = "#1f1f1d"
STYLE = {
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": "#e1e0d9",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
}
plt.rcParams.update(STYLE)


def _langs(df):
    return [l for l in LANGS if l in set(df.lang)] + sorted(set(df.lang) - set(LANGS))


def _name(lang):
    return LANG_NAME.get(lang, lang)


def _mean_curve(lens, model, lang, col="D", where=None):
    d = lens[(lens.model == model) & (lens.lang == lang)]
    if where is not None:
        d = d.merge(where, on=["fact_id", "lang", "prompt_idx"])
    if d.empty:
        return None, None, 0
    g = d.groupby("layer")[col]
    n = d.groupby(["fact_id", "prompt_idx"]).ngroups
    return g.mean().index.to_numpy(), g.mean().to_numpy(), n


def accuracy_table(acc: pd.DataFrame, metric: str = "top1_new") -> pd.DataFrame:
    """Mean of `metric` per model x language (e.g. top1_new, top1_old, full_prefers_new)."""
    return acc.groupby(["model", "lang"])[metric].mean().unstack("lang")[_langs(acc)]


def plot_accuracy(acc: pd.DataFrame, edit_tag: str, base_tag: str = "base", metric: str = "top1_new"):
    """Reference model vs trained model, per language: share of prompts where `metric` holds."""
    langs = _langs(acc)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(langs))
    w = 0.36
    for off, tag, color, label in [(-w / 2, base_tag, BEFORE, base_tag), (w / 2, edit_tag, LANG_COLOR["en"], edit_tag)]:
        sub = acc[(acc.model == tag) & acc.fact_id.isin(acc[acc.model == edit_tag].fact_id)]
        vals = [sub[sub.lang == l][metric].mean() for l in langs]
        bars = ax.bar(x + off, vals, w - 0.03, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0%}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [_name(l) for l in langs])
    ax.set(ylim=(0, 1.1), ylabel=metric, title=f"Output accuracy ({metric}): {base_tag} vs {edit_tag}")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_D_by_layer(lens: pd.DataFrame, edit_tag: str, base_tag: str = "base"):
    """Small multiples per language: mean D_l for the reference model (gray) and the trained one (color)."""
    langs = _langs(lens)
    fig, axes = plt.subplots(1, len(langs), figsize=(3.6 * len(langs), 3.6), sharey=True, squeeze=False)
    facts = lens[lens.model == edit_tag][["fact_id"]].drop_duplicates()
    for ax, lang in zip(axes[0], langs):
        for tag, color, label in [(base_tag, BEFORE, base_tag), (edit_tag, LANG_COLOR.get(lang, INK), edit_tag)]:
            sub = lens[lens.fact_id.isin(facts.fact_id)]
            x, y, n = _mean_curve(sub, tag, lang)
            if x is not None:
                ax.plot(x, y, color=color, label=f"{label} (n={n})")
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.set(title=_name(lang), xlabel="layer")
        ax.legend(loc="lower left", fontsize=8)
    axes[0][0].set_ylabel("D = log p(new) − log p(ref)")
    fig.suptitle("Preference for the edited answer per layer (logit lens, final position)", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_delta_D(lens: pd.DataFrame, edit_tag: str, base_tag: str = "base"):
    """One axis: D_after − D_before per layer, mean over prompts, one line per language."""
    k = ["fact_id", "lang", "prompt_idx", "layer"]
    a = lens[lens.model == edit_tag].set_index(k).D
    b = lens[lens.model == base_tag].set_index(k).D.reindex(a.index)
    dd = (a - b).groupby(["lang", "layer"]).mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lang in _langs(lens):
        if lang not in dd.index.get_level_values(0):
            continue
        s = dd.loc[lang]
        ax.plot(s.index, s.values, color=LANG_COLOR.get(lang, INK), label=_name(lang))
        ax.annotate(_name(lang), (s.index[-1], s.values[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.set(xlabel="layer (0 = embeddings)", ylabel=f"ΔD = D({edit_tag}) − D({base_tag})",
           title=f"How much {edit_tag} shifts each language vs {base_tag}, per layer")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_D_by_status(lens: pd.DataFrame, status: pd.DataFrame, edit_tag: str):
    """The proposal's key comparison: per target language, mean D_l (after edit) for
    successful vs failed transfer cases. English source rows are shown for reference."""
    st = status[status.model == edit_tag]
    targets = [l for l in _langs(st) if (st[st.lang == l].status.isin(STATUS_COLOR)).any()]
    if not targets:
        raise ValueError("no transfer_ok / transfer_fail rows to plot")
    src_rows = st[st.status == "source_ok"][["fact_id", "lang", "prompt_idx"]]
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.6), sharey=True, squeeze=False)
    for ax, lang in zip(axes[0], targets):
        x, y, n = _mean_curve(lens, edit_tag, "en", where=src_rows)
        if x is not None:
            ax.plot(x, y, color=BEFORE, lw=1.5, ls="--", label=f"English, learned (n={n})")
        for s, color in STATUS_COLOR.items():
            rows = st[(st.lang == lang) & (st.status == s)][["fact_id", "lang", "prompt_idx"]]
            x, y, n = _mean_curve(lens, edit_tag, lang, where=rows)
            if x is not None:
                ax.plot(x, y, color=color, label=f"{s.replace('_', ' ')} (n={n})")
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.set(title=_name(lang), xlabel="layer")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    axes[0][0].set_ylabel(f"D ({edit_tag})")
    fig.suptitle("Successful vs failed transfer: where do the curves separate?", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_stages(acc: pd.DataFrame, stages=("base", "round1", "round2"), metric: str = "top1",
                names: dict | None = None):
    """Per language: share of prompts whose top-1 token is the old (round-1) answer vs the new
    (round-2) answer, at each training stage. Shows round-1 learning, round-1 transfer, and how
    far round 2 overwrites it, in one picture.
    metric="norm" uses Rohan's forced choice instead (old vs new by mean per-token log-prob),
    so the two lines always sum to 1. `names` relabels the stages (e.g. {"base": "A", ...}) and
    switches the wording to "original"/"updated", as in the paper."""
    stages = [s for s in stages if s in set(acc.model)]
    langs = _langs(acc)
    acc = acc.copy()
    if metric == "norm":
        acc["_old"], acc["_new"] = acc.norm_margin < 0, acc.norm_margin > 0
        lines = [("_old", "#eb6834", "prefers original answer" if names else "prefers old answer"),
                 ("_new", "#2a78d6", "prefers updated answer" if names else "prefers new answer")]
    else:
        lines = [("top1_old", "#eb6834", "says old answer"), ("top1_new", "#2a78d6", "says new answer")]
    fig, axes = plt.subplots(1, len(langs), figsize=(3.2 * len(langs), 3.4), sharey=True, squeeze=False)
    x = np.arange(len(stages))
    for ax, lang in zip(axes[0], langs):
        d = acc[acc.lang == lang]
        for col, color, label in lines:
            y = [d[d.model == s][col].mean() for s in stages]
            ax.plot(x, y, color=color, marker="o", markersize=7, markeredgecolor="white", label=label)
        ax.set_xticks(x, [(names or {}).get(s_, s_) for s_ in stages])
        ax.set(title=_name(lang), ylim=(-0.05, 1.05))
    axes[0][0].set_ylabel("share of prompts (" + ("forced choice" if metric == "norm" else "top-1") + ")")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Original vs updated answer at each checkpoint" if names else "Old vs new answer at each training stage",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_training_history(history: pd.DataFrame):
    """From toy_finetune's history.csv: per language, share of prompts answering with the old
    (round-1) and new (round-2) answer after each epoch, rounds laid end to end. Shows whether
    a language picks the facts up with more training, levels off, or degrades."""
    h = history.copy()
    order = list(dict.fromkeys(h["round"]))
    offset, xs = 0, []
    for rnd in order:
        e = h[h["round"] == rnd].epoch
        xs.append(e + offset)
        offset += int(e.max()) if len(e) else 0
    h["x"] = pd.concat(xs)
    langs = [l for l in LANGS if f"{l}_old" in h] + sorted({c[:-4] for c in h if c.endswith("_old")} - set(LANGS))
    fig, axes = plt.subplots(1, len(langs), figsize=(3.4 * len(langs), 3.4), sharey=True, squeeze=False)
    bounds = [h[h["round"] == r].x.max() for r in order[:-1] if r != "start"]
    for ax, lang in zip(axes[0], langs):
        ax.plot(h.x, h[f"{lang}_old"], color="#eb6834", label="says old answer")
        ax.plot(h.x, h[f"{lang}_new"], color="#2a78d6", label="says new answer")
        for b in bounds:
            ax.axvline(b, color="#c3c2b7", lw=1, ls="--")
        ax.set(title=_name(lang), xlabel="epoch (round 1, then round 2)", ylim=(-0.05, 1.05))
    axes[0][0].set_ylabel("share of prompts (top-1)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Accuracy during training (dashed line: round 1 ends)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_onset(status: pd.DataFrame, edit_tag: str):
    """Strip plot: onset layer (first layer from which the edit's effect dD stays > margin),
    per language, for rows where the edit is correct at the output (source_ok / transfer_ok)."""
    st = status[(status.model == edit_tag) & status.status.isin(["source_ok", "transfer_ok"])]
    langs = _langs(st)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    rng = np.random.default_rng(0)
    for i, lang in enumerate(langs):
        v = st[st.lang == lang].onset_layer.dropna().to_numpy()
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=36, color=LANG_COLOR.get(lang, INK),
                   edgecolor="white", linewidth=1, zorder=3)
        if len(v):
            ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.set_yticks(range(len(langs)), [_name(l) for l in langs])
    ax.set(xlabel="onset layer of the edit's effect (bar = median)",
           title="Where the edit starts to act (successful rows)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_profile(status: pd.DataFrame, edit_tag: str):
    """Peak vs final effect of the edit (dD), one point per prompt, per language.
    On the diagonal: whatever the edit did mid-network survives to the output.
    Far below it: the edit was there in the middle layers but got lost late (decoding-type loss).
    Near the origin: the edit never reached this language (encoding-type failure)."""
    st = status[(status.model == edit_tag) & status.status.isin(
        ["source_ok", "source_fail", "transfer_ok", "transfer_fail"])]
    langs = _langs(st)
    fig, axes = plt.subplots(1, len(langs), figsize=(3.4 * len(langs), 3.4), sharex=True, sharey=True, squeeze=False)
    hi = max(1.0, np.nanmax(st[["peak_dD", "final_dD"]].to_numpy())) * 1.05 if len(st) else 1.0
    for ax, lang in zip(axes[0], langs):
        d = st[st.lang == lang]
        ok = d.status.isin(["source_ok", "transfer_ok"])
        ax.plot([0, hi], [0, hi], color="#c3c2b7", lw=1)
        ax.scatter(d.peak_dD[ok], d.final_dD[ok], s=40, color=LANG_COLOR.get(lang, INK),
                   edgecolor="white", linewidth=1, label="correct at output", zorder=3)
        ax.scatter(d.peak_dD[~ok], d.final_dD[~ok], s=40, facecolor="white",
                   edgecolor=LANG_COLOR.get(lang, INK), linewidth=1.5, label="wrong at output", zorder=3)
        ax.set(title=_name(lang), xlabel="peak ΔD")
        ax.legend(loc="upper left", fontsize=8)
    axes[0][0].set_ylabel("ΔD at output")
    fig.suptitle("How much of the edit's mid-network effect survives to the output", fontweight="bold")
    fig.tight_layout()
    return fig


MARGIN_COLS = {"norm": "norm_margin", "D": "D"}


def _margin(acc: pd.DataFrame, metric: str) -> pd.Series:
    """Forced-choice margin (new − old) per row: "norm" = Rohan's mean per-token score,
    "full" = whole-answer log-prob, "D" = first-token logit-lens D at the output."""
    if metric == "full":
        return acc.full_logp_new - acc.full_logp_old
    return acc[MARGIN_COLS[metric]]


def strict_transfer_table(acc: pd.DataFrame, stages=("base", "round1", "round2"), metric: str = "norm",
                          source: str = "en") -> pd.DataFrame:
    """Per target language, among facts that switched old→new in `source` between stages[1] and
    stages[2]: n = those where stages[1] prefers the old answer in this language, switches = how
    many of them prefer the new answer at stages[2], rate = switches / n, and base_rate = share of
    these facts the untrained model (stages[0]) already scored as new > old."""
    a = acc.assign(_m=_margin(acc, metric))
    m = a[a.model.isin(stages)].pivot_table(index=["fact_id", "lang"], columns="model", values="_m")
    s0, s1, s2 = stages
    src = m.xs(source, level="lang")
    switched = src.index[(src[s1] < 0) & (src[s2] > 0)]
    rows = []
    for lang in [l for l in _langs(a) if l != source]:
        x = m.xs(lang, level="lang").reindex(switched).dropna()
        reached = x[x[s1] < 0]
        rows.append(dict(lang=lang, source_switched=len(switched), n=len(reached),
                         switches=int((reached[s2] > 0).sum()),
                         rate=(reached[s2] > 0).mean() if len(reached) else np.nan,
                         base_rate=(x[s0] > 0).mean() if len(x) else np.nan))
    return pd.DataFrame(rows)


def plot_preference_accuracy(acc: pd.DataFrame, stages=("base", "round1", "round2"), metric: str = "norm",
                             names: dict | None = None):
    """Forced-choice preference per language at each stage: stages[0] and stages[1] scored against
    the original answer, stages[2] against the update, with a 50% chance line. `names` relabels
    the stages, e.g. {"base": "A", "round1": "B", "round2": "C"}."""
    names = names or {}
    a = acc.assign(_m=_margin(acc, metric))
    facts = set(a[a.model == stages[2]].fact_id)
    a = a[a.fact_id.isin(facts)]
    langs = _langs(a)
    colors = [BEFORE, "#eb6834", LANG_COLOR["en"]]
    what = ["prefers original", "prefers original", "prefers update"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x, w = np.arange(len(langs)), 0.27
    for j, (st, col, wh) in enumerate(zip(stages, colors, what)):
        d = a[a.model == st]
        v = [((d[d.lang == l]._m > 0) if j == 2 else (d[d.lang == l]._m < 0)).mean() * 100 for l in langs]
        bars = ax.bar(x + (j - 1) * w, v, w - 0.02, color=col, label=f"{names.get(st, st)}: {wh}")
        for b, val in zip(bars, v):
            ax.annotate(f"{val:.0f}", (b.get_x() + b.get_width() / 2, val), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    ax.axhline(50, color=INK, ls="--", lw=1)
    ax.text(-0.62, 51.5, "chance", fontsize=8, ha="left", color=INK)
    ax.set_xticks(x, [_name(l) for l in langs])
    ax.set(xlim=(-0.65, len(langs) - 0.5), ylim=(0, 108),
           ylabel=f"preference accuracy (%), {len(facts)} facts", title="Forced-choice preference by checkpoint")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_strict_transfer(acc: pd.DataFrame, stages=("base", "round1", "round2"), metric: str = "norm"):
    """Strict transfer per target language with counts, one bar per language in its color
    (see strict_transfer_table for the definition and the base rates)."""
    facts = set(acc[acc.model == stages[2]].fact_id)
    t = strict_transfer_table(acc[acc.fact_id.isin(facts)], stages, metric).sort_values("rate", ascending=False)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    xs = np.arange(len(t))
    bars = ax.bar(xs, t.rate * 100, 0.6, color=[LANG_COLOR.get(l, INK) for l in t.lang])
    for b, r in zip(bars, t.itertuples()):
        ax.annotate(f"{r.rate:.0%}\n({r.switches}/{r.n})", (b.get_x() + b.get_width() / 2, r.rate * 100),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(xs, [_name(l) for l in t.lang])
    ax.set(ylim=(0, max(80, float(t.rate.max() * 100 + 15))), ylabel="strict transfer (%)",
           title=f"Switch old→new, given English switched ({int(t.source_switched.iloc[0])} facts)")
    ax.grid(False)
    fig.tight_layout()
    return fig


def _gap_rows(gap: pd.DataFrame, position: str | None):
    if "position" in gap and position is not None:
        return gap[gap.position == position]
    return gap


def plot_alignment_gap(gap: pd.DataFrame, position: str | None = "last", checkpoints=("A", "B", "C")):
    """Sophie's alignment gap (S_same − S_different, layerwise_alignment_gap.csv), one panel per
    checkpoint, one line per English–target pair."""
    g = _gap_rows(gap, position)
    fig, axes = plt.subplots(1, len(checkpoints), figsize=(4 * len(checkpoints), 3.6), sharey=True, squeeze=False)
    for ax, ck in zip(axes[0], checkpoints):
        for lang in [l for l in LANGS if l in set(g.language)]:
            d = g[(g.checkpoint == ck) & (g.language == lang)].sort_values("layer")
            ax.plot(d.layer, d.A_gap, color=LANG_COLOR.get(lang, INK), label=f"English–{_name(lang)}")
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.set(title=f"Checkpoint {ck}", xlabel="layer (0 = embeddings)")
    axes[0][0].set_ylabel("alignment gap")
    axes[0][-1].legend(loc="upper left", fontsize=8)
    pos = f" ({position} token)" if position else ""
    fig.suptitle(f"Cross-lingual alignment gap{pos}", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_similarity_components(gap: pd.DataFrame, checkpoint: str = "C", position: str | None = "last"):
    """Same-fact vs different-fact cosine similarity per English–target pair: the two terms of the gap."""
    g = _gap_rows(gap, position)
    langs = [l for l in LANGS if l in set(g.language)]
    fig, axes = plt.subplots(1, len(langs), figsize=(4 * len(langs), 3.6), sharey=True, squeeze=False)
    for ax, lang in zip(axes[0], langs):
        d = g[(g.checkpoint == checkpoint) & (g.language == lang)].sort_values("layer")
        ax.plot(d.layer, d.S_same, color=LANG_COLOR.get(lang, INK), label="same fact")
        ax.plot(d.layer, d.S_different, color=BEFORE, ls="--", label="different facts")
        ax.set(title=f"English–{_name(lang)}", xlabel="layer (0 = embeddings)")
        ax.legend(loc="lower left", fontsize=8)
    axes[0][0].set_ylabel("cosine similarity")
    pos = f", {position} token" if position else ""
    fig.suptitle(f"Similarity of same vs different facts (checkpoint {checkpoint}{pos})", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_lens_alignment(lens: pd.DataFrame, gap: pd.DataFrame, edit_tag: str = "round2", ref_tag: str = "round1",
                        checkpoint: str = "C", position: str | None = "last", band=(22, 26)):
    """The two layer analyses on one axis: top, logit-lens ΔD = D(edit) − D(reference) per language;
    bottom, the alignment gap at `checkpoint`. The shaded band marks `band` (layers)."""
    if "lens_ok" in lens:
        lens = lens[lens.lens_ok.astype(bool)]
    k = ["fact_id", "lang", "prompt_idx", "layer"]
    a = lens[lens.model == edit_tag].set_index(k).D
    b = lens[lens.model == ref_tag].set_index(k).D.reindex(a.index)
    dd = (a - b).groupby(["lang", "layer"]).mean().unstack("lang")
    g = _gap_rows(gap, position)
    g = g[g.checkpoint == checkpoint].pivot_table(index="layer", columns="language", values="A_gap")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True)
    for lang in [l for l in ("en", "zh", "fr", "fi") if l in dd]:
        ax1.plot(dd.index, dd[lang], color=LANG_COLOR.get(lang, INK), label=_name(lang))
    for lang in [l for l in ("zh", "fr", "fi") if l in g]:
        ax2.plot(g.index, g[lang], color=LANG_COLOR.get(lang, INK), label=f"English–{_name(lang)}")
    for ax in (ax1, ax2):
        if band:
            ax.axvspan(*band, color="#e1e0d9", alpha=0.6, lw=0)
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.legend(loc="upper left", fontsize=8)
    ax1.set(ylabel=f"ΔD ({edit_tag} − {ref_tag})", title="Logit lens: where the update appears")
    ax2.set(ylabel=f"alignment gap (checkpoint {checkpoint})", xlabel="layer (0 = embeddings)",
            title="Hidden-state alignment with English" + (f" ({position} token)" if position else ""))
    if band:
        fig.suptitle(f"The update arrives where languages are most aligned (layers {band[0]}–{band[1]})",
                     fontweight="bold")
    fig.tight_layout()
    return fig


def plot_patching(patch: pd.DataFrame, position: str = "last"):
    """Activation patching, one panel per target language: mean Δ_l = D_patched − D_baseline when
    the same fact's English state is patched in at layer l (color), vs a different fact's English
    state (gray, the control). The gap between the lines is the fact-specific effect."""
    d = patch[patch.position == position]
    if d.empty:
        raise ValueError(f"no patching rows for position {position!r}")
    langs = _langs(d)
    fig, axes = plt.subplots(1, len(langs), figsize=(3.8 * len(langs), 3.6), sharey=True, squeeze=False)
    for ax, lang in zip(axes[0], langs):
        s = d[d.lang == lang].groupby("layer")[["delta", "delta_control"]].mean()
        n = d[d.lang == lang].fact_id.nunique()
        ax.plot(s.index, s.delta_control, color=BEFORE, lw=1.5, label="different fact (control)")
        ax.plot(s.index, s.delta, color=LANG_COLOR.get(lang, INK), label="same fact")
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.set(title=f"{_name(lang)} (n={n})", xlabel="patched layer")
        ax.legend(loc="upper left", fontsize=8)
    axes[0][0].set_ylabel("Δ = D(patched) − D(baseline)")
    fig.suptitle(f"Patching the English state into failed target runs ({position} position)", fontweight="bold")
    fig.tight_layout()
    return fig


def lens_grid(model, tok, prompt: str, every: int = 1, last_n: int | None = None):
    """Classic logit-lens table for one prompt: top-1 token per layer x position (deepest on top)."""
    from matplotlib.colors import LinearSegmentedColormap
    from .hooks import capture_residuals, encode, logit_lens, num_layers

    blue = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    show = lambda t, w=8: (lambda s: s if len(s) <= w else s[:w - 1] + "…")(t.replace(" ", "␣").replace("\n", "⏎"))
    ids, mask, pos = encode(tok, [prompt], next(model.parameters()).device)
    resid, _ = capture_residuals(model, ids, mask, pos)
    top_lp, top_id = logit_lens(model, resid[:, 0]).max(-1)            # [L+1, T]
    probs = top_lp.exp().cpu().numpy()
    L = num_layers(model)
    words = [[show(tok.decode([i])) for i in row] for row in top_id.tolist()]
    cols = [f"{j}:{show(tok.decode([t]))}" for j, t in enumerate(ids[0].tolist())]
    keep = [r for r in range(L + 1) if r % every == 0 or r == L][::-1]
    first = 0 if last_n is None else max(0, len(cols) - last_n)
    df = pd.DataFrame(words, index=["emb"] + [f"L{i}" for i in range(1, L + 1)], columns=cols).iloc[keep, first:]
    return (df.style.background_gradient(cmap=blue, gmap=probs[keep][:, first:], axis=None, vmin=0, vmax=1)
            .set_caption("Logit lens: top-1 token per layer (rows) and position (columns); shade = probability")
            .set_properties(**{"font-family": "monospace", "font-size": "11px"}))


def save_all(acc, lens, status, out_dir, edit_tag: str, base_tag: str = "base", stages=None,
             gap: pd.DataFrame | None = None, names: dict | None = None, formats=("png",)):
    """Write every report figure into out_dir/figures (one file per format). Returns the paths.
    `base_tag` is the reference model ("round1" for fictional updates). `stages`, if given
    (e.g. ("base", "round1", "round2")), adds the stage figures and, when the table has Rohan's
    forced-choice score, the preference-accuracy + strict-transfer figure. `gap` (Sophie's
    layerwise_alignment_gap.csv) adds the alignment figures and the combined lens/alignment figure.
    `names` relabels stages in the accuracy figure, e.g. {"base": "A", "round1": "B", "round2": "C"}.
    A file that is open elsewhere (locked) is reported and skipped."""
    from pathlib import Path
    figdir = Path(out_dir) / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    status = status[status.model == edit_tag]
    lens_all = lens
    if "lens_ok" in lens:   # rows whose old/new answers share a first token carry no lens signal
        lens = lens[lens.lens_ok.astype(bool)]
    has_norm = "norm_margin" in acc
    makers = {}
    if stages:
        makers["stages"] = lambda: plot_stages(acc, stages)
        if has_norm:
            makers["stages_forced_choice"] = lambda: plot_stages(acc, stages, metric="norm", names=names)
            makers["preference_accuracy"] = lambda: plot_preference_accuracy(acc, stages, "norm", names)
            makers["strict_transfer"] = lambda: plot_strict_transfer(acc, stages, "norm")
    makers |= {
        "accuracy_top1": lambda: plot_accuracy(acc, edit_tag, base_tag, "top1_new"),
        "accuracy_full_answer": lambda: plot_accuracy(acc, edit_tag, base_tag, "full_prefers_new"),
        "D_by_layer": lambda: plot_D_by_layer(lens, edit_tag, base_tag),
        "delta_D": lambda: plot_delta_D(lens, edit_tag, base_tag),
        "D_by_status": lambda: plot_D_by_status(lens, status, edit_tag),
        "onset": lambda: plot_onset(status, edit_tag),
        "profile": lambda: plot_profile(status, edit_tag),
    }
    if has_norm:
        makers["accuracy_forced_choice"] = lambda: plot_accuracy(acc, edit_tag, base_tag, "norm_prefers_new")
    if gap is not None:
        cks = [c for c in ("A", "B", "C") if c in set(gap.checkpoint)]
        makers |= {
            "alignment_gap": lambda: plot_alignment_gap(gap, "last", cks),
            "similarity_components": lambda: plot_similarity_components(gap, cks[-1], "last"),
            "lens_alignment": lambda: plot_lens_alignment(lens_all, gap, edit_tag, base_tag, cks[-1], "last"),
        }
        if "position" in gap and "subject" in set(gap.position):
            makers["alignment_gap_subject"] = lambda: plot_alignment_gap(gap, "subject", cks)
    paths = []
    for name, make in makers.items():
        try:
            fig = make()
        except (ValueError, KeyError) as e:
            print(f"skipped {name}: {e}")
            continue
        for fmt in formats:
            p = figdir / f"{name}.{fmt}"
            try:
                fig.savefig(p, dpi=160, bbox_inches="tight")
                paths.append(p)
            except PermissionError:
                print(f"could not write {p} (open in another program?)")
        plt.close(fig)
    return paths
