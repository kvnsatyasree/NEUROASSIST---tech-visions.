"""Build documentation figures: architecture diagram + results charts (docs/figures/*.png)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ART = HERE.parent / "artifacts"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

INK, MUTED = "#1f2933", "#52606d"
C = {"data": "#e3f2fd", "model": "#e8f5e9", "llm": "#fff3e0", "human": "#fce4ec", "eval": "#ede7f6"}


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=color, ec="#9aa5b1", lw=1.2))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=8.3, color=MUTED, linespacing=1.35)


def arrow(ax, a, b, text=""):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#616e7c"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.015, text, ha="center", fontsize=7.5, color=MUTED)


def architecture():
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.975, "Neuroassist: architecture", ha="center", va="top", fontsize=15, weight="bold", color=INK)
    # row 1: data -> classifier -> flag / localization
    box(ax, 0.02, 0.62, 0.17, 0.27, "Open dataset", "5,712 2D slices\n4 labels\nperceptual-hash dedup\ngroup-aware split\n70 / 15 / 15", C["data"])
    box(ax, 0.24, 0.62, 0.19, 0.27, "Classifier", "ResNet-18 (ImageNet)\nfine-tuned, 4 classes\nscore = 1 − P(no tumor)\nthreshold set on val\n(≥ 98% sensitivity)", C["model"])
    box(ax, 0.48, 0.62, 0.19, 0.27, "Flag + where to look", "FLAG if score ≥ 0.5\nGrad-CAM (layer3 × layer4,\nflip-averaged, skull band\nexcluded) → region 1 / 2\noutlined on the scan", C["model"])
    box(ax, 0.72, 0.62, 0.26, 0.27, "Draft note (hybrid)", "code: exact numbers + deferral\nlocal LLM (Qwen2.5-3B, Ollama):\n1–2 sentence interpretation\nfrom score + heat-map facts\nno API key · offline · private", C["llm"])
    arrow(ax, (0.19, 0.755), (0.24, 0.755), "slice")
    arrow(ax, (0.43, 0.755), (0.48, 0.755), "probs")
    arrow(ax, (0.67, 0.755), (0.72, 0.755), "facts")
    # row 2: guardrails -> radiologist
    box(ax, 0.72, 0.30, 0.26, 0.25, "Guardrails", "flag status set by code\nreject: flag contradiction,\ndefinite diagnosis, mm/cm,\n'lesion' on unflagged slice\n→ regenerate → rule-based draft", C["llm"])
    box(ax, 0.40, 0.30, 0.27, 0.25, "Radiologist (decides)", "worklist sorted by risk\nanonymous slice IDs\nmarked scan + heat map\nedit note · decision\n→ artifacts/reviews.jsonl", C["human"])
    arrow(ax, (0.85, 0.62), (0.85, 0.55))
    arrow(ax, (0.72, 0.425), (0.67, 0.425), "draft")
    box(ax, 0.02, 0.30, 0.33, 0.25, "Competition safeguards", "only open-dataset images accepted\n(upload matched by perceptual hash)\nlabels hidden unless TEST_MODE=1\nlimitations tab always available\nnot a medical device", C["human"])
    # row 3: evaluation
    box(ax, 0.02, 0.03, 0.96, 0.21, "Evaluation (held-out test split)",
        "Flags vs dataset labels: sensitivity, specificity, AUROC, CIs, per class, calibration     ·     "
        "Where-to-look: deletion test vs random regions\n"
        "Summaries: rule checks + LLM-as-judge (scores + yes/no fact extraction)     ·     "
        "Judge sanity check on deliberately corrupted drafts     ·     10 app tests     ·     reproduce.sh",
        C["eval"])
    fig.savefig(OUT / "architecture.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def results():
    f = json.loads((ART / "flag_metrics.json").read_text())
    s = json.loads((ART / "summary_metrics.json").read_text())
    L = json.loads((ART / "localization_metrics.json").read_text())

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    names = ["Sensitivity", "Specificity", "PPV", "NPV"]
    vals = [f["sensitivity"], f["specificity"], f["ppv"], f["npv"]]
    b = ax[0].bar(names, vals, color="#2f6fde")
    ax[0].set_ylim(0.9, 1.005); ax[0].set_title(f"Flags vs labels (test n={f['n']}, AUROC {f['auroc']:.4f})")
    ax[0].bar_label(b, labels=[f"{v:.1%}" for v in vals], fontsize=9)

    cls = list(L["by_class_beats_random_mean"])
    v = [L["by_class_beats_random_mean"][c] for c in cls]
    b = ax[1].bar(cls, v, color="#2a9d8f")
    ax[1].axhline(0.5, ls="--", c="grey", lw=1); ax[1].text(2.45, 0.51, "chance", fontsize=8, color="grey", ha="right")
    ax[1].set_ylim(0, 1); ax[1].set_title("Where-to-look: marked region beats\nrandom region (deletion test)")
    ax[1].bar_label(b, labels=[f"{x:.0%}" for x in v], fontsize=9)

    sc = s["judge_sanity_check"]
    labels = ["Raw LLM\nrules pass", "Final\nrules pass", "Corrupted caught\n(judge score)", "Corrupted caught\n(judge extract)", "Corrupted caught\n(rules)"]
    v = [s["raw_llm_all_rules_pass_rate"], s["all_rules_pass_rate"], sc["judge_detected_rate"],
         sc["judge_extraction_detected_rate"], sc["rules_detected_rate"]]
    b = ax[2].bar(labels, v, color=["#e76f51", "#2a9d8f", "#e9c46a", "#2a9d8f", "#2a9d8f"])
    ax[2].set_ylim(0, 1.08); ax[2].set_title(f"Summaries (n={s['n_summaries']}) and judge sanity check")
    ax[2].bar_label(b, labels=[f"{x:.0%}" for x in v], fontsize=9); ax[2].tick_params(axis="x", labelsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT / "results_summary.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    results()
    print("figures written to", OUT)
