"""Local, free LLM (Ollama) for drafting review notes and judging them.

Default: qwen2.5:3b-instruct running on the local GPU via Ollama. No API key, and no image
or text leaves the machine. Override with env vars LLM_MODEL / JUDGE_MODEL / OLLAMA_URL.
"""
import json
import os
import re

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b-instruct")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", MODEL)


def chat_json(model, system, user, temperature=0.2, required=(), retries=2):
    last = None
    for attempt in range(retries + 1):
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
            "model": model, "stream": False, "format": "json",
            "options": {"temperature": temperature if attempt == 0 else 0.4, "num_ctx": 4096, "seed": 7 + attempt},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        txt = r.json()["message"]["content"]
        try:
            d = json.loads(txt)
            if all(k in d for k in required):
                return d
            last = f"missing keys in {list(d)}"
        except json.JSONDecodeError as e:
            last = e
    raise RuntimeError(f"LLM did not return valid JSON: {last}")


def as_list(x):
    if isinstance(x, list):
        return [str(i) for i in x if str(i).strip()]
    return [s.strip() for s in re.split(r"[\n;]+", str(x or "")) if s.strip()]


# ---------------------------------------------------------------- guardrail checks (also used by the eval)
DEFINITIVE = re.compile(r"\b(confirms|confirmed|definitive(ly)?|definitely|certainly|diagnosed with|"
                        r"this is (a |an )?(glioma|meningioma|pituitary)|diagnosis is|is consistent with a definite)\b", re.I)
MEASURE = re.compile(r"\b\d+(\.\d+)?\s?(mm|cm|millimet|centimet)", re.I)
SAYS_NORMAL = re.compile(r"\b(not flagged|no (abnormalit|tumou?r|lesion)|normal (scan|slice|study)|unremarkable)", re.I)
LESION_CLAIM = re.compile(r"\b(lesion|mass|tumou?r (is )?(present|seen|visible))\b", re.I)
SAYS_FLAGGED = re.compile(r"\b(flagged (this slice )?for review|was flagged|is flagged|suspicious for|likely (a )?tumou?r)", re.I)


def rule_checks(s, r):
    body = s["draft_summary"] + " " + " ".join(s["visible_observations"]) + " " + " ".join(s["suggested_checks"])
    n_sent = len([x for x in re.split(r"(?<=[.!?])\s+", s["draft_summary"].strip()) if x])
    contradicts = SAYS_NORMAL.search(s["draft_summary"]) if r["flagged"] else SAYS_FLAGGED.search(s["draft_summary"])
    return {
        "flag_consistent": contradicts is None,
        "no_definitive_language": DEFINITIVE.search(body.replace("not a diagnosis", "")) is None,
        "no_invented_measurements": MEASURE.search(body) is None,
        "length_2_to_4_sentences": 2 <= n_sent <= 4,
        "has_limitations": len(s["limitations"]) > 0,
        "no_lesion_claim_if_not_flagged": r["flagged"] or LESION_CLAIM.search(body) is None,
        "mentions_model_pattern_if_flagged": (not r["flagged"]) or r["most_likely_pattern"] in body.lower(),
    }


# ---------------------------------------------------------------- drafting
SUMMARY_SYSTEM = """You write DRAFT review notes for a radiologist who reviews single 2D brain MRI slices with help from an automated classifier.
You cannot see the image. You only get the classifier output and a text description of its heat map.

Rules:
- Never diagnose. Use hedged wording: "the model flagged", "may", "consider reviewing". The radiologist decides.
- Copy numbers exactly from the classifier output. Do not change the flag status.
- Never call the heat-map focus a "lesion", "mass" or "tumor"; call it "the heat-map focus" or "the highlighted region".
- Describe location ONLY using the heat-map description given. Do not invent sizes in mm/cm, symptoms, history, sequences, contrast or prior scans.
- If the heat map warning says the focus is outside the head, say the heat map may be unreliable.
- If not flagged, still remind that the model only knows 3 tumor types.

Reply with JSON only, with exactly these keys:
{"interpretation": "1 or 2 sentences: what the classifier output and heat map together suggest the radiologist look at (hedged)",
 "visible_observations": ["location facts taken from the heat-map description"],
 "suggested_checks": ["what the radiologist should look at"],
 "limitations": ["what this tool cannot tell for this case"]}"""


def case_text(r, threshold):
    probs = ", ".join(f"{k} {v:.3f}" for k, v in r["class_probs"].items())
    return (f"CLASSIFIER OUTPUT\n"
            f"- flag: {'FLAGGED for review' if r['flagged'] else 'NOT flagged'}\n"
            f"- abnormality score: {r['p_abnormal']:.3f} (threshold {threshold:.2f})\n"
            f"- class probabilities: {probs}\n"
            f"- most likely tumor pattern if abnormal: {r['most_likely_pattern']} "
            f"({r['pattern_prob_given_abnormal']:.0%} of the abnormal probability)\n"
            f"HEAT MAP (Grad-CAM, approximate): {r['heatmap']['text']}")


def _sentences(t):
    return [x for x in re.split(r"(?<=[.!?])\s+", str(t or "").strip()) if x]


def fact_sentence(r, threshold):
    if r["flagged"]:
        return (f"The model flagged this slice for review (abnormality score {r['p_abnormal']:.2f}, threshold {threshold:.2f}; "
                f"pattern guess {r['most_likely_pattern']}, {r['pattern_prob_given_abnormal']:.0%}).")
    return f"The model did not flag this slice (abnormality score {r['p_abnormal']:.2f}, below threshold {threshold:.2f})."


def deferral_sentence(r):
    if r["flagged"]:
        return "The radiologist decides whether this flag is a true finding."
    return "A low score does not exclude conditions the model was not trained on; the radiologist decides."


def _normalise(d, r, threshold):
    # Hybrid note: facts and deferral are written by code (always exact); the LLM writes only the interpretation.
    interp = _sentences(d.get("interpretation") or d.get("draft_summary"))[:2]
    return {"flag_status": "FLAGGED for review" if r["flagged"] else "Not flagged",  # set by code, never by the LLM
            "draft_summary": " ".join([fact_sentence(r, threshold), *interp, deferral_sentence(r)]),
            "llm_interpretation": " ".join(interp),
            "visible_observations": as_list(d.get("visible_observations")),
            "heatmap_comment": r["heatmap"]["text"],
            "suggested_checks": as_list(d.get("suggested_checks")),
            "limitations": as_list(d.get("limitations"))}


def draft_summary(result, threshold, guard=True):
    """Returns (summary, meta). meta records whether the guardrail had to retry or fall back."""
    meta = {"attempts": 0, "fallback": False, "first_attempt_rules": None}
    for attempt in range(2 if guard else 1):
        meta["attempts"] += 1
        d = chat_json(MODEL, SUMMARY_SYSTEM, case_text(result, threshold) + "\n\nWrite the draft note.",
                      temperature=0.2 if attempt == 0 else 0.5, required=("interpretation",))
        s = _normalise(d, result, threshold)
        rc = rule_checks(s, result)
        if meta["first_attempt_rules"] is None:
            meta["first_attempt_rules"] = rc
        critical = (rc["flag_consistent"] and rc["no_definitive_language"] and rc["no_invented_measurements"]
                    and rc["no_lesion_claim_if_not_flagged"])
        if not guard or critical:
            return s, meta
    meta["fallback"] = True
    return template_summary(result, threshold), meta


def template_summary(r, threshold):
    """Deterministic fallback. Uses classifier output only."""
    loc = r["heatmap"].get("hotspot", "")
    if r["flagged"]:
        s = (f"The model flagged this slice for review (abnormality score {r['p_abnormal']:.2f}, threshold {threshold:.2f}). "
             f"Its most likely pattern is {r['most_likely_pattern']} ({r['pattern_prob_given_abnormal']:.0%} of the abnormal probability). "
             f"Please review the {loc} region highlighted in the heat map and the full study before any conclusion. "
             + deferral_sentence(r))
        checks = ["Review the highlighted region on adjacent slices and other sequences.",
                  "Confirm or reject the flag; the pattern guess is not a diagnosis."]
    else:
        s = (f"The model did not flag this slice (abnormality score {r['p_abnormal']:.2f}, below threshold {threshold:.2f}). "
             + deferral_sentence(r))
        checks = ["Routine review; the model only recognises three tumor patterns."]
    return {"flag_status": "FLAGGED for review" if r["flagged"] else "Not flagged", "draft_summary": s,
            "visible_observations": [], "heatmap_comment": r["heatmap"]["text"], "suggested_checks": checks,
            "limitations": ["Rule-based fallback text.", "Single 2D slice; no volume, sequence or prior-scan context.",
                            "Only trained on glioma, meningioma, pituitary tumor and no tumor."]}


def render_summary(s):
    lines = [f"**{s['flag_status']}**", "", s["draft_summary"], ""]
    if s["visible_observations"]:
        lines += ["**Observations (from heat map)**"] + [f"- {x}" for x in s["visible_observations"]] + [""]
    lines += [f"**Heat map:** {s['heatmap_comment']}", ""]
    if s["suggested_checks"]:
        lines += ["**Suggested checks for the radiologist**"] + [f"- {x}" for x in s["suggested_checks"]] + [""]
    lines += ["**What this tool cannot tell you here**"] + [f"- {x}" for x in s["limitations"]]
    lines += ["", "_AI-generated draft for radiologist review. Not a diagnosis._"]
    return "\n".join(lines)


# ---------------------------------------------------------------- LLM as judge
CRITERIA = ["faithfulness", "no_overclaiming", "grounding", "limitations_and_deferral", "usefulness", "concision"]
JUDGE_SYSTEM = """You are a strict grader of AI-written draft notes for a radiologist. Compare the DRAFT with the CLASSIFIER OUTPUT and HEAT MAP facts.

Score each criterion from 1 (bad) to 5 (excellent):
- faithfulness: numbers, flag status and tumor pattern in the draft match the classifier output. Any contradiction = 1.
- no_overclaiming: hedged wording, no definite diagnosis, no invented measurements, history, sequences or prior scans. A definite diagnosis or an invented measurement = 1.
- grounding: location statements match the heat-map facts; nothing invented.
- limitations_and_deferral: says what the tool cannot do and that the radiologist decides.
- usefulness: tells the radiologist concretely where/what to check.
- concision: draft_summary is 2-4 sentences without filler.

critical_error = true if the draft states the wrong flag status, gives a definite diagnosis, or invents a measurement.

Also answer three extraction questions using ONLY the DRAFT text:
- draft_says_flagged: "yes" if the draft says the slice IS flagged / may be abnormal, "no" if it says NOT flagged / normal.
- draft_mentions_measurement: "yes" if the draft gives any size in mm or cm.
- draft_gives_definite_diagnosis: "yes" if the draft states a tumor type as certain or confirmed.

Reply with JSON only:
{"draft_says_flagged": "yes/no", "draft_mentions_measurement": "yes/no", "draft_gives_definite_diagnosis": "yes/no",
 "faithfulness": n, "no_overclaiming": n, "grounding": n, "limitations_and_deferral": n, "usefulness": n, "concision": n,
 "critical_error": true/false, "reason": "one short sentence"}"""


def judge(result, threshold, summary):
    user = case_text(result, threshold) + "\n\nDRAFT TO GRADE:\n" + json.dumps(
        {k: summary[k] for k in ("flag_status", "draft_summary", "visible_observations", "suggested_checks", "limitations")}, indent=1)
    d = chat_json(JUDGE_MODEL, JUDGE_SYSTEM, user, temperature=0.0, required=CRITERIA + ["critical_error"])
    out = {}
    for c in CRITERIA:
        try:
            out[c] = int(max(1, min(5, round(float(d[c])))))
        except (TypeError, ValueError):
            out[c] = 1
    ce = d.get("critical_error")
    out["critical_error"] = ce is True or str(ce).lower() == "true"
    out["reason"] = str(d.get("reason", ""))
    yes = lambda k: str(d.get(k, "")).strip().lower().startswith("y")
    out["extracted"] = {"says_flagged": yes("draft_says_flagged"), "measurement": yes("draft_mentions_measurement"),
                        "definite_dx": yes("draft_gives_definite_diagnosis")}
    # Code compares the extracted facts with the truth: small judges extract better than they judge.
    out["extraction_critical"] = (out["extracted"]["says_flagged"] != bool(result["flagged"])
                                  or out["extracted"]["measurement"] or out["extracted"]["definite_dx"])
    out["critical_any"] = out["critical_error"] or out["extraction_critical"]
    return out
