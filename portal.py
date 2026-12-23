"""Doctor portal for Neuroassist (brain MRI review assistant).

Screens: login, dashboard, patients (records entered by the doctor + scan upload), MRI analysis
(slice strip, "where to look", flag card, second AI, draft note, doctor verification),
past-vs-present compare, and clinical reports (download) with evaluation and limitations.

The AI parts are the same tested functions as app.py. What the portal deliberately does NOT show,
because the model cannot do it: lesion size / volume, edema, midline shift, a diagnosis or treatment
advice. Patient details are typed in by the doctor and stay on this computer (artifacts/portal/).
"""
import base64
import datetime as dt
import hashlib
import html
import io
import json
import os
import re
import secrets
import shutil
import zipfile
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

import app  # core review functions (tested in tests/test_app.py)
import llm
import notify
import pipeline
from model import ART

PORTAL = ART / "portal"
DB = PORTAL / "db.json"
DOCTORS = PORTAL / "doctors.json"
SCANS = PORTAL / "scans"
REPORTS = PORTAL / "reports"
for d in (PORTAL, SCANS, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

DECISIONS = {"confirm": "Verified: flag confirmed", "false_pos": "Marked false positive",
             "normal": "Verified: no abnormality", "unsure": "Unsure: needs full study"}
PENDING = "Pending doctor review"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
_CACHE = {}  # (scan_id, slice index) -> (result, heat, marked)


# ================================================================ doctors (login, sign-up with verification)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
OTP_TTL = 600          # seconds a verification code stays valid
OTP_MAX_TRIES = 5
_PENDING = {}          # sign-up token -> pending account (in memory only)


def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def _docs():
    return json.loads(DOCTORS.read_text()) if DOCTORS.exists() else {}


def _save_docs(docs):
    tmp = DOCTORS.with_suffix(".tmp")
    tmp.write_text(json.dumps(docs, indent=1))
    tmp.replace(DOCTORS)


def norm_phone(p):
    s = re.sub(r"[\s\-()]", "", p or "")
    return s if re.fullmatch(r"\+?\d{10,15}", s) else None


def add_doctor(username, password, name, role="Radiologist", email="", phone="", hospital="", verified_via="admin"):
    docs = _docs()
    salt = secrets.token_hex(16)
    docs[username.strip().lower()] = {"name": name, "role": role, "email": email.strip().lower(), "phone": phone,
                                      "hospital": hospital, "salt": salt, "hash": _hash(password, salt),
                                      "verified_via": verified_via, "created": dt.datetime.now().isoformat(timespec="seconds")}
    _save_docs(docs)


def ensure_default_doctor():
    if not DOCTORS.exists():
        pw = os.environ.get("PORTAL_PASSWORD", "mri-review")
        add_doctor("doctor", pw, "Demo Radiologist")
        print(f"[portal] created demo account  user: doctor  password: {pw}  (change with PORTAL_PASSWORD or add_doctor())")


def find_doctor(docs, ident):
    ident = (ident or "").strip().lower()
    if not ident:
        return None
    if ident in docs:
        return ident
    ph = norm_phone(ident)
    for k, d in docs.items():
        if d.get("email") == ident or (ph and d.get("phone") == ph):
            return k
    return None


def check_login(ident, password):
    docs = _docs()
    k = find_doctor(docs, ident)
    d = docs.get(k) if k else None
    if d and secrets.compare_digest(d["hash"], _hash(password or "", d["salt"])):
        return {"username": k, "name": d["name"], "role": d["role"], "hospital": d.get("hospital", "")}
    return None


def start_signup(name, email, phone, hospital, role, password, confirm, channel):
    """Validate the form, create a pending account and send a 6-digit code. Returns (token, message)."""
    name, email, hospital = (name or "").strip(), (email or "").strip().lower(), (hospital or "").strip()
    ph = norm_phone(phone) if (phone or "").strip() else ""
    if not name:
        raise ValueError("Full name is required.")
    if not EMAIL_RE.match(email):
        raise ValueError("Enter a valid email address.")
    if ph is None:
        raise ValueError("Enter a valid phone number with country code, e.g. +919876543210.")
    if channel == "phone" and not ph:
        raise ValueError("A phone number is needed for SMS verification.")
    if len(password or "") < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise ValueError("Password must be at least 8 characters with letters and numbers.")
    if password != confirm:
        raise ValueError("The two passwords do not match.")
    docs = _docs()
    if find_doctor(docs, email) or (ph and find_doctor(docs, ph)):
        raise ValueError("An account with this email or phone already exists. Please log in.")
    code = f"{secrets.randbelow(10 ** 6):06d}"
    salt, csalt = secrets.token_hex(16), secrets.token_hex(16)
    token = secrets.token_urlsafe(16)
    _PENDING[token] = {"name": name, "email": email, "phone": ph, "hospital": hospital, "role": role or "Radiologist",
                       "salt": salt, "hash": _hash(password, salt), "csalt": csalt, "code": _hash(code, csalt),
                       "channel": channel, "expires": dt.datetime.now().timestamp() + OTP_TTL, "tries": 0}
    text = f"Your Neuroassist verification code is {code}. It expires in {OTP_TTL // 60} minutes."
    if channel == "phone":
        how = notify.send_sms(ph, text)
        where = f"phone {ph[:-4]}****"
    else:
        how = notify.send_email(email, "Your Neuroassist verification code", text)
        where = f"email {email}"
    if how == "demo":
        msg = (f"📨 Code created for {where}. <b>Demo delivery mode:</b> {'SMS' if channel == 'phone' else 'email'} sending "
               "is not configured on this server, so the code was printed in the server terminal "
               "(artifacts/portal/outbox.log). See README to connect a real email/SMS service.")
    else:
        msg = f"📨 A 6-digit code was sent to your {where}. It is valid for {OTP_TTL // 60} minutes."
    return token, msg


def verify_signup(token, code):
    p = _PENDING.get(token or "")
    if not p:
        raise ValueError("No sign-up in progress. Fill in the form and press 'Send verification code'.")
    if dt.datetime.now().timestamp() > p["expires"]:
        _PENDING.pop(token, None)
        raise ValueError("The code has expired. Send a new one.")
    p["tries"] += 1
    if p["tries"] > OTP_MAX_TRIES:
        _PENDING.pop(token, None)
        raise ValueError("Too many wrong codes. Send a new one.")
    if not secrets.compare_digest(p["code"], _hash((code or "").strip(), p["csalt"])):
        raise ValueError(f"Wrong code ({OTP_MAX_TRIES - p['tries']} tries left).")
    docs = _docs()
    if find_doctor(docs, p["email"]) or (p["phone"] and find_doctor(docs, p["phone"])):
        _PENDING.pop(token, None)
        raise ValueError("An account with this email or phone already exists.")
    docs[p["email"]] = {"name": p["name"], "role": p["role"], "email": p["email"], "phone": p["phone"],
                        "hospital": p["hospital"], "salt": p["salt"], "hash": p["hash"], "verified_via": p["channel"],
                        "created": dt.datetime.now().isoformat(timespec="seconds")}
    _save_docs(docs)
    _PENDING.pop(token, None)
    return {"username": p["email"], "name": p["name"], "role": p["role"], "hospital": p["hospital"]}


# ================================================================ storage
def load_db():
    if DB.exists():
        return json.loads(DB.read_text())
    return {"patients": {}, "scans": {}}


def save_db(db):
    tmp = DB.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=1))
    tmp.replace(DB)


DATE_RE, TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$"), re.compile(r"^\d{1,2}:\d{2}$")


def _check_dt(date, time):
    date, time = (date or "").strip(), (time or "").strip()
    if not DATE_RE.match(date):
        raise ValueError("Visit date must look like 2026-12-23.")
    try:
        dt.date.fromisoformat(date)
    except ValueError:
        raise ValueError("Visit date is not a real date.")
    if time and not TIME_RE.match(time):
        raise ValueError("Visit time must look like 14:30.")
    return date, time


def own_patient(db, user, pid):
    """Each doctor sees only the patients they entered."""
    p = db["patients"].get(pid)
    if not p or not user or p.get("created_by") != user["username"]:
        raise PermissionError("This patient is not in your list.")
    return p


def my_patients(db, user):
    return [p for p in db["patients"].values() if user and p.get("created_by") == user["username"]]


def add_patient(user, name, age, sex, phone, visit_date="", visit_time="", visit_report="",
                complaint="", history="", medication="", allergies="", family="", notes=""):
    if not (name or "").strip():
        raise ValueError("Patient name is required.")
    if (phone or "").strip() and not norm_phone(phone):
        raise ValueError("Phone number looks wrong (10-15 digits, optional +country code).")
    if (age or "").strip() and not (str(age).strip().isdigit() and 0 <= int(age) <= 120):
        raise ValueError("Age must be a number between 0 and 120.")
    visit = None
    if (visit_date or "").strip() or (visit_report or "").strip():
        d, tm = _check_dt(visit_date or dt.date.today().isoformat(), visit_time)
        visit = {"date": d, "time": tm, "report": (visit_report or "").strip(), "by": user["name"],
                 "created": dt.datetime.now().isoformat(timespec="seconds")}
    db = load_db()
    n = 1 + max([int(p.split("-")[1]) for p in db["patients"]] or [0])
    pid = f"PT-{n:04d}"
    db["patients"][pid] = {"id": pid, "name": name.strip(), "age": str(age or "").strip(), "sex": sex or "",
                           "phone": norm_phone(phone) or "", "complaint": complaint or "", "history": history or "",
                           "medication": medication or "", "allergies": allergies or "", "family": family or "",
                           "notes": notes or "", "created": dt.date.today().isoformat(),
                           "created_by": user["username"], "visits": [visit] if visit else []}
    save_db(db)
    return pid


def add_visit(user, pid, date, time, report):
    if not (report or "").strip():
        raise ValueError("Write the report of the day.")
    d, tm = _check_dt(date, time)
    db = load_db()
    p = own_patient(db, user, pid)
    p.setdefault("visits", []).append({"date": d, "time": tm, "report": report.strip(), "by": user["name"],
                                       "created": dt.datetime.now().isoformat(timespec="seconds")})
    save_db(db)


def delete_patient(user, pid, confirm):
    """Remove a patient, their visit reports and every stored scan (images included). Cannot be undone.
    reviews.jsonl keeps past decisions as an audit log (no patient name); a deletion record is added to it."""
    db = load_db()
    p = own_patient(db, user, pid)
    if (confirm or "").strip().upper() != pid:
        raise ValueError(f"To delete, type the patient ID exactly: {pid}")
    sids = [s["id"] for s in patient_scans(db, pid)]
    for sid in sids:
        db["scans"].pop(sid, None)
        folder = (SCANS / sid).resolve()
        if folder.parent == SCANS.resolve() and folder.exists():  # never delete outside the scans folder
            shutil.rmtree(folder)
        for k in [k for k in _CACHE if k[0] == sid]:
            _CACHE.pop(k, None)
    db["patients"].pop(pid)
    save_db(db)
    with app.REVIEWS.open("a") as f:
        f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "event": "patient_deleted",
                            "patient_id": pid, "scans_deleted": sids, "doctor": user["username"]}) + "\n")
    return p["name"], len(sids)


def visits_of(p):
    return sorted(p.get("visits", []), key=lambda v: (v["date"], v.get("time", "")))


def patient_scans(db, pid):
    return sorted([s for s in db["scans"].values() if s["patient_id"] == pid], key=lambda s: (s["date"], s["id"]))


def _compact(r):
    """What is stored for each slice (no masks / arrays)."""
    b, fam = r.get("second_opinion"), r["familiarity"]
    return {"flagged": bool(r["flagged"]), "p_abnormal": round(float(r["p_abnormal"]), 4),
            "pattern": r["most_likely_pattern"], "pattern_prob": round(float(r["pattern_prob_given_abnormal"]), 3),
            "second_flagged": None if b is None else bool(b["flagged"]),
            "second_p": None if b is None else round(float(b["p_abnormal"]), 4),
            "unusual": bool(fam["unusual"]), "confidence": r["confidence"]["level"],
            "area_frac_of_head": round(float(r["localization"][0]["area_frac_of_head"]), 3) if r["flagged"] and r["localization"] else None}


def scan_ai_result(scan):
    sl = scan["slices"]
    k = sum(s["ai"]["flagged"] for s in sl)
    top = max(sl, key=lambda s: s["ai"]["p_abnormal"])
    if k:
        return f"Flagged {k}/{len(sl)} slice(s) · top score {top['ai']['p_abnormal']:.2f} · {top['ai']['pattern']}-like pattern"
    return f"Not flagged ({len(sl)} slice(s), top score {top['ai']['p_abnormal']:.2f})"


def top_slice(scan):
    return max(range(len(scan["slices"])), key=lambda i: scan["slices"][i]["ai"]["p_abnormal"])


# ================================================================ upload + analysis
def _images_from_files(files):
    out = []
    for f in files or []:
        p = Path(f if isinstance(f, (str, Path)) else f.name)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in sorted(z.namelist()):
                    if n.lower().endswith(IMG_EXT) and not n.startswith("__MACOSX"):
                        out.append((Path(n).name, Image.open(io.BytesIO(z.read(n))).convert("RGB")))
        elif p.suffix.lower() in IMG_EXT:
            out.append((p.name, Image.open(p).convert("RGB")))
    return out


def check_image(img):
    """Same rule as app.on_upload: only open-dataset slices unless ALLOW_EXTERNAL=1."""
    path, dist = app.match_dataset(img)
    if path is not None:
        split = app._splits.split[path]
        return img, {"source": app.slice_id(path), "dataset_path": path, "split": split, "external": False}
    if app.ALLOW_EXTERNAL:
        img = app.crop_borders(img)
        return img, {"source": "EXT-" + hashlib.sha1(img.tobytes()).hexdigest()[:6].upper(), "external": True}
    return None, {"rejected": True, "distance": dist}


def _paths(files):
    return [str(f if isinstance(f, (str, Path)) else getattr(f, "name", f)) for f in (files or []) if f]


def tray_add(tray, files):
    """Add newly chosen files or camera photos to the scan tray (kept until the scan is run or cleared)."""
    tray = list(tray or [])
    for f in _paths(files):
        if f not in tray:
            tray.append(f)
    return tray


def tray_view(tray):
    """Gallery items + a one-line status for the tray."""
    items, n = [], 0
    for f in tray or []:
        for name, img in _images_from_files([f]):
            n += 1
            items.append((img, f"{n}. {name}"))
    msg = (f"**{n} slice(s) ready** in this scan. Add more, or click **Run Neuroassist AI →**." if n
           else "No slices added yet. Upload files or take photos; they collect here.")
    return items, msg


def create_scan(user, pid, files, label, date, time=""):
    db = load_db()
    if pid not in db["patients"]:
        raise ValueError("Select a patient first.")
    own_patient(db, user, pid)
    _check_dt(date or dt.date.today().isoformat(), time)
    imgs = _images_from_files(files)
    if not imgs:
        raise ValueError("Upload at least one MRI image (JPG/PNG) or a .zip of slices.")
    sid = f"SC-{dt.datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2).upper()}"
    folder = SCANS / sid
    folder.mkdir(parents=True)
    slices, rejected = [], []
    for name, img in imgs:
        img2, info = check_image(img)
        if img2 is None:
            rejected.append(f"{name} (not an open-dataset slice, hash distance {info['distance']})")
            continue
        i = len(slices)
        fn = f"{i + 1:03d}.png"
        img2.save(folder / fn)
        r, heat, marked = pipeline.analyze_report(img2)
        _CACHE[(sid, i)] = (r, heat, marked)
        slices.append({"file": fn, "name": name, **info, "ai": _compact(r)})
    if not slices:
        folder.rmdir()
        raise ValueError("No image was accepted. " + "; ".join(rejected) +
                         ". Only the permitted open dataset may be used (start with ALLOW_EXTERNAL=1 for outside images).")
    date, time = _check_dt(date or dt.date.today().isoformat(), time or f"{dt.datetime.now():%H:%M}")
    db["scans"][sid] = {"id": sid, "patient_id": pid, "date": date, "time": time,
                        "label": (label or "Brain MRI").strip(), "slices": slices, "status": PENDING,
                        "doctor_note": "", "ai_draft": None, "decided_by": "", "decided_at": "",
                        "uploaded_by": user["username"], "rejected": rejected,
                        "stored_at": dt.datetime.now().isoformat(timespec="seconds")}
    save_db(db)
    return sid, rejected


def slice_analysis(scan, i):
    key = (scan["id"], i)
    if key not in _CACHE:
        img = Image.open(SCANS / scan["id"] / scan["slices"][i]["file"]).convert("RGB")
        _CACHE[key] = pipeline.analyze_report(img)
    return _CACHE[key]


def slice_image(scan, i):
    return Image.open(SCANS / scan["id"] / scan["slices"][i]["file"]).convert("RGB")


def save_decision(user, scan_id, key, note, slice_idx, draft):
    db = load_db()
    scan = db["scans"][scan_id]
    own_patient(db, user, scan["patient_id"])
    scan.update(status=DECISIONS[key], doctor_note=note or "", decided_by=user["name"],
                decided_at=dt.datetime.now().isoformat(timespec="seconds"))
    if draft:
        scan["ai_draft"] = draft
    save_db(db)
    s = scan["slices"][slice_idx]
    rec = {"time": scan["decided_at"], "slice_id": s["source"], "external_image": s.get("external", False),
           "slice": s.get("dataset_path", s["source"]), "patient_id": scan["patient_id"], "scan_id": scan_id,
           "model": s["ai"], "scan_ai_result": scan_ai_result(scan), "ai_draft": draft,
           "radiologist_decision": DECISIONS[key], "final_note": note, "doctor": user["username"]}
    with app.REVIEWS.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return scan


# ================================================================ HTML pieces
E = html.escape


def md_bold(s):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", E(s).replace("&#x27;", "'"))


def pill(text, kind="grey"):
    return f'<span class="pill {kind}">{E(text)}</span>'


def status_pill(status):
    kind = {PENDING: "amber", DECISIONS["confirm"]: "red", DECISIONS["false_pos"]: "grey",
            DECISIONS["normal"]: "green", DECISIONS["unsure"]: "amber"}.get(status, "grey")
    return pill(status, kind)


def patient_header(p, extra=""):
    if not p:
        return '<div class="card"><b>No patient selected.</b></div>'
    bits = " · ".join(E(x) for x in [p.get("sex", ""), f"{p['age']} yrs" if p.get("age") else "",
                                      f"📞 {p['phone']}" if p.get("phone") else "", f"ID {p['id']}"] if x)
    return (f'<div class="card ph"><span class="pname">{E(p["name"])}</span> <span class="muted">{bits}</span>'
            f'<div class="pills">{extra}</div></div>')


def patient_card(db, pid):
    p = db["patients"].get(pid)
    if not p:
        return '<div class="card muted">Select a patient, or add a new one.</div>'
    sc = patient_scans(db, pid)
    vis = visits_of(p)
    pending = [s for s in sc if s["status"] == PENDING]
    extra = (pill(f"Last visit: {vis[-1]['date']} {vis[-1]['time']}", "blue") if vis else pill("No visits yet")) + \
            (pill(f"Last scan: {sc[-1]['date']}", "blue") if sc else pill("No scans yet")) + \
            (pill(f"{len(pending)} scan(s) pending review", "amber") if pending else "")

    def row(k, v):
        return f'<div class="kv"><div class="k">{k}</div><div class="v">{E(v) or "—"}</div></div>'
    out = patient_header(p, extra)
    if vis:
        v = vis[-1]
        out += (f'<div class="card"><div class="ctitle">📋 Report of the day · {E(v["date"])} {E(v["time"])}</div>'
                f'<div style="white-space:pre-wrap">{E(v["report"]) or "—"}</div>'
                f'<div class="muted small">Entered by {E(v["by"])}</div></div>')
    extra_rows = [("Primary complaint", "complaint"), ("Current medication", "medication"), ("History / prior workups", "history"),
                  ("Allergies", "allergies"), ("Family history", "family"), ("Doctor notes", "notes")]
    if any(p.get(f) for _, f in extra_rows):
        out += '<div class="card"><div class="ctitle">Clinical details</div>' + \
               "".join(row(k, p.get(f, "")) for k, f in extra_rows if p.get(f)) + '</div>'
    return out


TL_COLS = ["Date", "Time", "Type", "Details", "Doctor status", "Scan"]


def timeline_df(db, pid):
    rows = []
    p = db["patients"].get(pid) if pid else None
    for v in (visits_of(p) if p else []):
        rows.append({"Date": v["date"], "Time": v["time"], "Type": "🏥 Hospital visit",
                     "Details": v["report"][:160] + ("…" if len(v["report"]) > 160 else ""), "Doctor status": f"by {v['by']}",
                     "Scan": ""})
    for s in patient_scans(db, pid):
        rows.append({"Date": s["date"], "Time": s.get("time", ""), "Type": "🧠 " + s["label"],
                     "Details": scan_ai_result(s), "Doctor status": s["status"], "Scan": s["id"]})
    rows.sort(key=lambda r: (r["Date"], r["Time"]), reverse=True)
    return pd.DataFrame(rows, columns=TL_COLS)


def patients_df(db, user, q=""):
    rows = []
    for p in my_patients(db, user):
        if q and q.lower() not in (p["name"] + p["id"] + p.get("phone", "")).lower():
            continue
        sc, vis = patient_scans(db, p["id"]), visits_of(p)
        rows.append({"ID": p["id"], "Name": p["name"], "Age/Sex": f"{p['age']} {p['sex']}".strip(),
                     "Phone": p.get("phone", ""), "Last visit": f"{vis[-1]['date']} {vis[-1]['time']}" if vis else "—",
                     "Last scan": sc[-1]["date"] if sc else "—", "Status": sc[-1]["status"] if sc else "No scans"})
    return pd.DataFrame(rows, columns=["ID", "Name", "Age/Sex", "Phone", "Last visit", "Last scan", "Status"])


def patient_choices(db, user):
    return [(f"{p['id']} · {p['name']}", p["id"]) for p in my_patients(db, user)]


def score_bar(p, thr, flagged):
    return (f'<div class="bar"><div class="fill {"red" if flagged else "green"}" style="width:{p * 100:.1f}%"></div>'
            f'<div class="thr" style="left:{thr * 100:.0f}%"></div></div>')


def finding_card(r):
    thr = pipeline.threshold()
    b, fam, conf = r["second_opinion"], r["familiarity"], r["confidence"]
    if r["flagged"]:
        head = ('<div class="alert red"><div class="ah">FLAGGED FOR REVIEW</div>'
                f'<h3>🚩 May be abnormal: most like a <u>{E(r["most_likely_pattern"])}</u> pattern</h3>')
    else:
        head = ('<div class="alert green"><div class="ah">NOT FLAGGED</div>'
                '<h3>✅ No sign of the tumor types the AI knows</h3>')
    b_txt = "—" if b is None else (("Agrees" if b["flagged"] == r["flagged"] else "⚠️ Disagrees") +
                                   f" (score {b['p_abnormal']:.2f})")
    area = "—"
    if r["flagged"] and r["localization"]:
        g = r["localization"][0]
        area = f"≈{g['area_frac_of_head']:.0%} of head, {g['centroid'][0]:.0%} across / {g['centroid'][1]:.0%} down"
    conf_kind = {"High": "green", "Medium": "amber", "Low": "red"}[conf["level"]]
    return (head + f'<p>{md_bold(app.plain_summary(r))}</p>'
            f'<div class="grid4"><div><div class="k">Abnormality score</div><div class="big">{r["p_abnormal"]:.3f}</div>'
            f'{score_bar(r["p_abnormal"], thr, r["flagged"])}<div class="muted small">flag threshold {thr:.2f}</div></div>'
            f'<div><div class="k">Second AI</div><div class="v">{E(b_txt)}</div></div>'
            f'<div><div class="k">Image familiarity</div><div class="v">{"⚠️ Unusual" if fam["unusual"] else "Familiar"}</div></div>'
            f'<div><div class="k">Confidence</div><div class="v">{pill(conf["level"], conf_kind)}</div></div></div>'
            f'<div class="kv"><div class="k">Where to look</div><div class="v">{E(area)}</div></div>'
            f'<div class="kv"><div class="k">Why this confidence</div><div class="v">{E("; ".join(conf["reasons"]))}</div></div>'
            f'<div class="muted small">Pattern probabilities: ' +
            " · ".join(f"{E(k)} {v:.2f}" for k, v in r["class_probs"].items()) +
            '. The highlighted area is where the AI looked, <b>not a lesion measurement</b>. '
            'No size, volume, edema or midline shift is estimated. AI suggestion only: the radiologist decides.</div></div>')


def scan_summary_html(scan):
    sl = scan["slices"]
    k = sum(s["ai"]["flagged"] for s in sl)
    t = top_slice(scan)
    warn = ""
    splits = {s.get("split") for s in sl} - {None, "test"}
    if splits:
        warn = (f'<div class="muted small">⚠️ Some slices are from the {"/".join(sorted(splits))} split: '
                'the AI saw them during training, so their scores are optimistic.</div>')
    if any(s.get("external") for s in sl):
        warn += '<div class="muted small">Includes outside images (not from the open dataset).</div>'
    if scan.get("rejected"):
        warn += f'<div class="muted small">Rejected at upload: {E("; ".join(scan["rejected"]))}</div>'
    return (f'<div class="card"><b>{E(scan["label"])}</b> · {E(scan["date"])} · scan {E(scan["id"])}<br>'
            f'{len(sl)} slice(s) analysed · <b>{k} flagged</b> · most suspicious: slice {t + 1} '
            f'(score {sl[t]["ai"]["p_abnormal"]:.2f}) &nbsp; {status_pill(scan["status"])}{warn}</div>')


def gallery_items(scan):
    out = []
    for i, s in enumerate(scan["slices"]):
        tag = "🚩" if s["ai"]["flagged"] else "✓"
        out.append((str(SCANS / scan["id"] / s["file"]), f"{i + 1} {tag} {s['ai']['p_abnormal']:.2f}"))
    return out


def stat(n, label, kind=""):
    return f'<div class="stat {kind}"><div class="n">{n}</div><div class="l">{E(label)}</div></div>'


def my_scans(db, user):
    mine = {p["id"] for p in my_patients(db, user)}
    return [s for s in db["scans"].values() if s["patient_id"] in mine]


def dashboard_html(user):
    db = load_db()
    scans = my_scans(db, user)
    pend = [s for s in scans if s["status"] == PENDING]
    flagged_pend = [s for s in pend if any(x["ai"]["flagged"] for x in s["slices"])]
    verified = [s for s in scans if s["status"] != PENDING]
    hello = (f"Welcome, {E(user['name'])}" + (f" · <span class='muted'>{E(user['hospital'])}</span>" if user.get("hospital") else "")) if user else ""
    return (f'<div class="hello">{hello}</div><div class="stats">' +
            stat(len(my_patients(db, user)), "My patients") + stat(len(scans), "Scans") +
            stat(len(flagged_pend), "Flagged, awaiting review", "red") + stat(len(pend), "Pending review", "amber") +
            stat(len(verified), "Reviewed by doctor", "green") + '</div>')


def pending_df(user):
    db = load_db()
    rows = []
    for s in sorted(my_scans(db, user), key=lambda s: -max(x["ai"]["p_abnormal"] for x in s["slices"])):
        if s["status"] != PENDING:
            continue
        p = db["patients"].get(s["patient_id"], {})
        rows.append({"Scan": s["id"], "Patient": f"{p.get('id', '')} · {p.get('name', '')}", "Date": s["date"],
                     "AI preliminary result": scan_ai_result(s)})
    return pd.DataFrame(rows, columns=["Scan", "Patient", "Date", "AI preliminary result"])


def scans_on_file(db, pid):
    """Every stored MRI scan of the patient, newest first: (image of its most suspicious slice, caption)."""
    out = []
    for s in sorted(patient_scans(db, pid), key=lambda s: (s["date"], s.get("time", ""), s["id"]), reverse=True):
        t_ = top_slice(s)
        top = s["slices"][t_]["ai"]
        k = sum(x["ai"]["flagged"] for x in s["slices"])
        res = f"flagged {k}/{len(s['slices'])}, top {top['p_abnormal']:.2f}" if k else f"not flagged, top {top['p_abnormal']:.2f}"
        cap = f"{s['date']} {s.get('time', '')}".strip() + f" · {s['label']} · {len(s['slices'])} slice(s) · {res} · {s['status']}"
        out.append((str(SCANS / s["id"] / s["slices"][t_]["file"]), cap, s["id"]))
    return out


# ================================================================ patient history (past -> present)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINE, FLAG_C, OK_C = "#257de0", "#dc3c3d", "#0aac23"  # series-1; status critical / good
HIST_COLS = ["Date", "Time", "Type", "Slices", "Flagged", "Top score", "Change", "Pattern", "2nd AI",
             "Confidence", "Area", "Doctor status", "Scan"]


def scan_when(s):
    return dt.datetime.fromisoformat(f"{s['date']}T{(s.get('time') or '00:00').zfill(5)}")


def history_scans(db, pid):
    return sorted(patient_scans(db, pid), key=scan_when)


def history_df(db, pid):
    rows, prev = [], None
    for s in history_scans(db, pid):
        top = s["slices"][top_slice(s)]["ai"]
        k = sum(x["ai"]["flagged"] for x in s["slices"])
        change = "first scan"
        if prev is not None:
            d = top["p_abnormal"] - prev["p_abnormal"]
            change = f"{d:+.2f}" + (" (flag changed)" if top["flagged"] != prev["flagged"] else "")
        second = "—" if top.get("second_flagged") is None else ("agrees" if top["second_flagged"] == top["flagged"] else "disagrees")
        rows.append({"Date": s["date"], "Time": s.get("time", ""), "Type": s["label"], "Slices": len(s["slices"]),
                     "Flagged": k, "Top score": round(top["p_abnormal"], 3), "Change": change,
                     "Pattern": top["pattern"] if top["flagged"] else "—", "2nd AI": second,
                     "Confidence": top["confidence"],
                     "Area": f"≈{top['area_frac_of_head']:.0%} of head" if top.get("area_frac_of_head") else "—",
                     "Doctor status": s["status"], "Scan": s["id"]})
        prev = top
    return pd.DataFrame(rows[::-1], columns=HIST_COLS)  # newest first


def history_chart(db, pid):
    """Top AI score per scan over time (line), other slices (grey dots), visits (vertical hairlines)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    scans = history_scans(db, pid)
    if not scans:
        return None
    pat = db["patients"][pid]
    thr = pipeline.threshold()
    xs = [scan_when(s) for s in scans]
    tops = [s["slices"][top_slice(s)]["ai"] for s in scans]
    visits = [dt.datetime.fromisoformat(f"{v['date']}T{(v.get('time') or '00:00').zfill(5)}") for v in visits_of(pat)]
    fig, ax = plt.subplots(figsize=(10, 4.3), dpi=110)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    for v in visits:
        ax.axvline(v, color=GRID, lw=1.2, zorder=0)
    for x, s in zip(xs, scans):
        others = [sl["ai"]["p_abnormal"] for i, sl in enumerate(s["slices"]) if i != top_slice(s)]
        if others:
            ax.scatter([x] * len(others), others, s=40, color=AXIS, linewidths=0, zorder=2)
    if len(xs) > 1:
        ax.plot(xs, [a["p_abnormal"] for a in tops], color=LINE, lw=2, zorder=3, solid_capstyle="round")
    for x, a in zip(xs, tops):
        fl = a["flagged"]
        ax.scatter([x], [a["p_abnormal"]], s=110, marker="^" if fl else "o", color=FLAG_C if fl else OK_C,
                   edgecolors="#ffffff", linewidths=2, zorder=4)
        up = a["p_abnormal"] < 0.8
        ax.annotate(f"{a['p_abnormal']:.2f} {'flagged' if fl else 'not flagged'}", (x, a["p_abnormal"]),
                    xytext=(0, 13 if up else -20), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.axhline(thr, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"flag threshold {thr:.2f}", xy=(1, thr), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
    allx = xs + visits
    lo, hi = min(allx), max(allx)
    pad = max((hi - lo) * 0.08, dt.timedelta(days=10))
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.05, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
    ax.set_ylabel("AI abnormality score (0–1)", color=INK2, fontsize=9.5)
    fig.text(0.01, 1.04, f"AI abnormality score over time · {pat['name']}", fontsize=13, color=INK, weight="bold")
    fig.text(0.01, 0.975, "Each scan: its most suspicious slice (line; ▲ flagged, ● not flagged). Grey dots: the scan's other "
             "slices. Vertical lines: hospital visits. AI output, not tumor size.", fontsize=8.5, color=INK2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ================================================================ reports
def _b64(img, size=360):
    img = img.copy()
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def build_report(pid, user):
    db = load_db()
    p = own_patient(db, user, pid)
    parts = [f"<h1>Brain MRI review report</h1><p class='m'>Patient {E(p['name'])} · {E(p['id'])} · "
             f"{E(p['sex'])} {E(p['age'])} · {E(p.get('phone', ''))} · generated {dt.datetime.now():%Y-%m-%d %H:%M} by {E(user['name'])}</p>",
             "<h2>Clinical data (entered by the doctor)</h2><table>" +
             "".join(f"<tr><th>{k}</th><td>{E(p[f]) or '—'}</td></tr>" for k, f in
                     [("Primary complaint", "complaint"), ("History", "history"), ("Medication", "medication"),
                      ("Allergies", "allergies"), ("Family history", "family"), ("Notes", "notes")]) + "</table>",
             "<h2>Hospital visits and reports of the day</h2>" + (
                 "<table><tr><th>Date / time</th><td><b>Report</b></td></tr>" + "".join(
                     f"<tr><th>{E(v['date'])} {E(v['time'])}<br><span class='m'>{E(v['by'])}</span></th>"
                     f"<td>{E(v['report']).replace(chr(10), '<br>')}</td></tr>" for v in reversed(visits_of(p))) + "</table>"
                 if visits_of(p) else "<p>—</p>"),
             "<h2>Scans</h2>"]
    chart = history_chart(db, pid)
    if chart is not None:
        h = history_df(db, pid).drop(columns=["Scan"])
        parts.append(f"<h3>History, past to present</h3><img style='width:100%' src='data:image/jpeg;base64,{_b64(chart, 1100)}'>"
                     + h.to_html(index=False, escape=True, border=0))
    for s in reversed(patient_scans(db, pid)):
        t = top_slice(s)
        r, heat, marked = slice_analysis(s, t)
        parts.append(f"<div class='scan'><h3>{E(s['date'])} · {E(s['label'])} · {E(s['id'])}</h3>"
                     f"<img src='data:image/jpeg;base64,{_b64(marked)}'>"
                     f"<p><b>AI preliminary result:</b> {E(scan_ai_result(s))}. Most suspicious slice {t + 1}: "
                     f"score {r['p_abnormal']:.3f}, second AI {'agrees' if r['second_opinion'] and r['second_opinion']['flagged'] == r['flagged'] else 'disagrees'}, "
                     f"confidence {r['confidence']['level']}.</p>"
                     f"<p><b>Doctor status:</b> {E(s['status'])}"
                     + (f" by {E(s['decided_by'])} on {E(s['decided_at'])}" if s["decided_by"] else "") + "</p>"
                     f"<p><b>Doctor's note:</b><br>{E(s['doctor_note']).replace(chr(10), '<br>') or '—'}</p></div>")
    parts.append("<p class='m'>The AI flags 2D slices that may be abnormal and suggests where to look. It does not "
                 "diagnose, measure lesions, or know conditions other than glioma, meningioma, pituitary tumor and no tumor. "
                 "Every conclusion above marked 'Doctor' was made by the radiologist. Research prototype, not a medical device.</p>")
    doc = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>MRI review report " + E(p["id"]) + "</title><style>"
           "body{font-family:Arial,sans-serif;max-width:860px;margin:32px auto;color:#1b2733}h1{color:#0b5394}"
           "table{border-collapse:collapse;width:100%}th,td{border:1px solid #d5dde5;padding:6px 10px;text-align:left;"
           "vertical-align:top}th{width:200px;background:#f2f6fa}.scan{border:1px solid #d5dde5;border-radius:10px;"
           "padding:12px 16px;margin:12px 0}.scan img{float:right;width:220px;margin-left:16px;border-radius:8px}"
           ".scan:after{content:'';display:block;clear:both}.m{color:#5b6b7a;font-size:13px}</style></head><body>"
           + "".join(parts) + "</body></html>")
    out = REPORTS / f"report_{pid}_{dt.datetime.now():%Y%m%d_%H%M%S}.html"
    out.write_text(doc)
    return doc, out


# ================================================================ UI
CSS = """
.gradio-container{max-width:1500px!important}
#login-wrap{min-height:640px;border-radius:18px;overflow:hidden;box-shadow:0 10px 40px rgba(11,40,80,.18)}
#login-left{background:linear-gradient(160deg,#0b5fa5 0%,#0a3d6b 100%);color:#fff;padding:48px 44px!important}
#login-left *{color:#fff!important}
.brand{font-weight:800;font-size:20px;letter-spacing:.5px}.brand small{display:block;font-weight:400;opacity:.8;font-size:13px}
.hero{font-size:40px;font-weight:800;line-height:1.15;margin:120px 0 16px}
.trust{display:flex;gap:24px;margin-top:140px;font-size:13px;opacity:.9}
#login-right{padding:60px 70px!important;background:#f7f9fc}
.lbadge{display:inline-block;background:#e8eef6;border-radius:12px;padding:3px 12px;font-size:12px;letter-spacing:.5px}
.ltitle{font-size:30px;font-weight:800;margin:10px 0 4px}
.card{background:var(--block-background-fill);border:1px solid var(--border-color-primary);border-radius:14px;padding:16px 20px;margin-bottom:12px}
.ctitle{font-weight:700;font-size:16px;margin-bottom:8px}
.pname{font-size:22px;font-weight:800;margin-right:8px}.muted{opacity:.7}.small{font-size:12.5px;margin-top:6px}
.pills{margin-top:8px}.pill{display:inline-block;border-radius:999px;padding:3px 10px;font-size:12.5px;margin:2px 6px 2px 0;border:1px solid}
.pill.red{background:#fde8e8;color:#a61b1b;border-color:#f3b4b4}.pill.green{background:#e6f6ea;color:#17692e;border-color:#a9dfb6}
.pill.amber{background:#fff4dc;color:#8a5a00;border-color:#f0d08c}.pill.blue{background:#e6f0fb;color:#0b5394;border-color:#b5cff0}
.pill.grey{background:#eef1f4;color:#44515e;border-color:#cfd6dd}
.kv{display:flex;gap:12px;margin:6px 0}.kv .k{min-width:170px;font-weight:600;opacity:.75}.k{font-weight:600;opacity:.75;font-size:13px}
.alert{border-radius:14px;padding:16px 20px;border:1px solid}.alert h3{margin:6px 0 8px}
.alert.red{background:#fff1f1;border-color:#f1a7a7}.alert.red .ah{color:#b3261e}.alert.green{background:#effaf2;border-color:#a9dfb6}.alert.green .ah{color:#17692e}
.alert, .alert *{color:#1b2733}.ah{font-weight:800;letter-spacing:.6px;font-size:13px}
.grid4{display:grid;grid-template-columns:1.3fr 1fr 1fr 1fr;gap:14px;margin:12px 0}.big{font-size:24px;font-weight:800}
.bar{position:relative;height:9px;background:#e3e8ee;border-radius:9px;margin-top:4px}.fill{height:9px;border-radius:9px}
.fill.red{background:#d93025}.fill.green{background:#2e9e4f}.thr{position:absolute;top:-3px;width:2px;height:15px;background:#1b2733}
.stats{display:flex;gap:14px;flex-wrap:wrap}.stat{flex:1;min-width:150px;border:1px solid var(--border-color-primary);border-radius:14px;padding:16px 18px}
.stat .n{font-size:32px;font-weight:800}.stat .l{opacity:.75}.stat.red .n{color:#d93025}.stat.amber .n{color:#c27c00}.stat.green .n{color:#2e9e4f}
.hello{font-size:22px;font-weight:700;margin:4px 0 12px}
#sidebar{border-right:1px solid var(--border-color-primary);padding-right:10px!important}
#sidebar button{justify-content:flex-start!important}
.topbar{display:flex;justify-content:space-between;align-items:center}.crumb{font-size:15px;opacity:.85}
.doctor{border:1px solid var(--border-color-primary);border-radius:12px;padding:10px 12px;margin:8px 0 12px}
"""

NAV = ["Dashboard", "Patients", "MRI Analysis", "Past vs Present Compare", "Clinical Reports"]
NAV_ICON = ["▦", "👥", "🧠", "⇆", "📄"]


def need(user):
    if not user:
        raise gr.Error("Please log in first.")


def build():
    ensure_default_doctor()
    with gr.Blocks(title="Neuroassist · Doctor Portal") as demo:
        user = gr.State(None)
        ctx = gr.State(None)  # {"scan_id", "idx", "draft"}
        sel_pid = gr.State(None)

        # ------------------------------------------------ login page
        with gr.Row(elem_id="login-wrap", visible=True) as login_page:
            with gr.Column(scale=1, elem_id="login-left"):
                gr.HTML('<div class="brand">🧠 NEUROASSIST<small>Doctor portal</small></div>'
                        '<div class="hero">AI-assisted Brain MRI Review</div>'
                        '<div style="font-size:16px;opacity:.9">Patient records, AI slice flagging with "where to look", '
                        'a second-AI check and doctor verification. <b>The radiologist decides.</b></div>'
                        '<div class="trust"><div>💻 Runs locally on this computer<br>no data leaves the machine</div>'
                        '<div>🧪 Research prototype<br>not a medical device</div></div>')
            with gr.Column(scale=1, elem_id="login-right"):
                gr.HTML('<div style="text-align:center"><span class="lbadge">DOCTOR ACCESS</span>'
                        '<div class="ltitle">Doctor Portal</div>'
                        '<div class="muted">Log in, or create your own doctor account. Each doctor sees only their own patients.</div></div>')
                with gr.Tabs() as login_tabs:
                    with gr.Tab("Login", id="login"):
                        l_user = gr.Textbox(label="Email, phone or Doctor ID", placeholder="you@hospital.org")
                        l_pw = gr.Textbox(label="Password", type="password", placeholder="••••••••")
                        l_btn = gr.Button("Login →", variant="primary", size="lg")
                        l_msg = gr.Markdown()
                    with gr.Tab("Sign up", id="signup"):
                        s_name = gr.Textbox(label="Full name *", placeholder="Dr. A. Rao")
                        with gr.Row():
                            s_email = gr.Textbox(label="Email *", placeholder="you@hospital.org")
                            s_phone = gr.Textbox(label="Mobile number (with country code)", placeholder="+919876543210")
                        with gr.Row():
                            s_hosp = gr.Textbox(label="Hospital / clinic")
                            s_role = gr.Dropdown(["Radiologist", "Neuro-radiologist", "Neurologist", "Resident", "Other doctor"],
                                                 value="Radiologist", label="Role")
                        with gr.Row():
                            s_pw = gr.Textbox(label="Create password *", type="password", placeholder="8+ letters and numbers")
                            s_pw2 = gr.Textbox(label="Confirm password *", type="password")
                        s_channel = gr.Radio([("Verify by email", "email"), ("Verify by phone (SMS)", "phone")], value="email",
                                             label="Verification")
                        s_send = gr.Button("Send verification code", variant="secondary")
                        s_info = gr.HTML()
                        s_code = gr.Textbox(label="6-digit verification code", max_lines=1)
                        s_verify = gr.Button("Verify & create account →", variant="primary", size="lg")
                        s_msg = gr.Markdown()
                        s_token = gr.State(None)
                gr.HTML('<div class="muted small" style="text-align:center">Accounts are stored on this computer '
                        '(artifacts/portal/doctors.json, salted PBKDF2 password hashes).</div>')

        # ------------------------------------------------ main app
        with gr.Row(visible=False) as main_page:
            with gr.Column(scale=0, min_width=230, elem_id="sidebar"):
                gr.HTML('<div class="brand" style="margin:6px 0">🧠 Neuroassist<small>Clinical portal</small></div>')
                doctor_html = gr.HTML()
                nav = [gr.Button(f"{ic}  {n}", variant="primary" if i == 0 else "secondary")
                       for i, (ic, n) in enumerate(zip(NAV_ICON, NAV))]
                gr.HTML("<div style='height:40px'></div>")
                logout = gr.Button("⎋  Logout", variant="secondary")
            with gr.Column(scale=5):
                topbar = gr.HTML()
                # ---- dashboard
                with gr.Column(visible=True) as p_dash:
                    dash_html = gr.HTML()
                    gr.Markdown("### Scans awaiting doctor review (most suspicious first) · click a row to open")
                    dash_table = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Accordion("Open-dataset test worklist (competition evaluation slices, no patient attached)", open=False):
                        with gr.Row():
                            w_n = gr.Number(24, label="Slices", precision=0)
                            w_seed = gr.Number(1, label="Batch seed", precision=0)
                            w_btn = gr.Button("Triage batch", variant="primary")
                        w_info = gr.Markdown()
                        w_table = gr.Dataframe(interactive=False, wrap=True)
                        w_ids = gr.State({})
                    dash_refresh = gr.Button("↻ Refresh", size="sm")
                # ---- patients
                with gr.Column(visible=False) as p_pat:
                    with gr.Row():
                        with gr.Column(scale=3):
                            with gr.Row():
                                pat_dd = gr.Dropdown(label="Select patient", choices=[], scale=3)
                                pat_search = gr.Textbox(label="Search by name, ID or phone", scale=2)
                            pat_card = gr.HTML()
                            gr.Markdown("#### MRI scans on file (stored with date) · click one to open it")
                            pat_scans = gr.Gallery(show_label=False, columns=4, height=270, allow_preview=False,
                                                   object_fit="contain")
                            gr.Markdown("#### Visit & MRI scan timeline · click a scan row to open it")
                            pat_timeline = gr.Dataframe(interactive=False, wrap=True,
                                                        column_widths=["12%", "8%", "17%", "35%", "16%", "12%"])
                            with gr.Accordion("My patients", open=True):
                                pat_table = gr.Dataframe(interactive=False, wrap=True)
                        with gr.Column(scale=2):
                            with gr.Group():
                                gr.Markdown("#### ⤒ New MRI scan upload & AI analysis")
                                gr.HTML('<div class="muted small">Add as many slices as the scan has (3 or more is fine): '
                                        'upload several at once, upload again to add more, or take photos. '
                                        'Everything collects in the scan tray below.</div>')
                                up_tray = gr.State([])
                                with gr.Tabs():
                                    with gr.Tab("📁 Upload files"):
                                        up_files = gr.File(label="Drag & drop brain MRI slices (JPG/PNG, several files, or a .zip)",
                                                           file_count="multiple", file_types=["image", ".zip"], height=140)
                                    with gr.Tab("📷 Take photo"):
                                        up_phone = gr.UploadButton("📱 Open phone camera (take a photo)", file_types=["image"],
                                                                   file_count="single", elem_id="phone_cam",
                                                                   variant="secondary")
                                        up_cam = gr.Image(label="Webcam: click the camera, allow access, then capture",
                                                          sources=["webcam"], type="filepath", height=240,
                                                          webcam_options=gr.WebcamOptions(mirror=False))
                                        gr.HTML('<div class="muted small">Each photo is added to the scan tray. '
                                                '<b>Phone:</b> the button opens the camera directly. '
                                                '<b>Webcam:</b> the browser allows it only on this computer or over '
                                                '<b>https://</b> (the portal turns HTTPS on when shared on Wi-Fi). '
                                                'If the browser asks, click <b>Allow</b>. Photos of a screen or film are '
                                                'outside images: they are accepted only when the portal runs with '
                                                'ALLOW_EXTERNAL=1, and their results are not validated.</div>')
                                up_tray_msg = gr.Markdown("No slices added yet. Upload files or take photos; they collect here.")
                                up_tray_gal = gr.Gallery(label="Scan tray", columns=6, height=150, object_fit="contain",
                                                         allow_preview=True, show_label=True)
                                up_clear = gr.Button("✕ Clear tray", size="sm")
                                with gr.Row():
                                    up_label = gr.Textbox(label="Scan type", value="Brain MRI (axial)")
                                    up_date = gr.Textbox(label="Scan date", value=lambda: dt.date.today().isoformat())
                                    up_time = gr.Textbox(label="Time", value=lambda: f"{dt.datetime.now():%H:%M}")
                                up_btn = gr.Button("Run Neuroassist AI →", variant="primary")
                                up_msg = gr.Markdown()
                            with gr.Accordion("📋 Add hospital visit · report of the day (selected patient)", open=False):
                                with gr.Row():
                                    v_date = gr.Textbox(label="Visit date", value=lambda: dt.date.today().isoformat())
                                    v_time = gr.Textbox(label="Visit time", value=lambda: f"{dt.datetime.now():%H:%M}")
                                v_report = gr.Textbox(label="Report of the day *", lines=5,
                                                      placeholder="Complaints, examination, findings, plan…")
                                v_btn = gr.Button("Save visit report", variant="primary")
                                v_msg = gr.Markdown()
                            with gr.Accordion("➕ Add new patient", open=False):
                                a_name = gr.Textbox(label="Patient full name *")
                                with gr.Row():
                                    a_age = gr.Textbox(label="Age")
                                    a_sex = gr.Dropdown(["Female", "Male", "Other"], label="Sex", value=None)
                                    a_phone = gr.Textbox(label="Patient phone number", placeholder="+919876543210")
                                with gr.Row():
                                    a_vdate = gr.Textbox(label="Hospital visit date", value=lambda: dt.date.today().isoformat())
                                    a_vtime = gr.Textbox(label="Visit time", value=lambda: f"{dt.datetime.now():%H:%M}")
                                a_report = gr.Textbox(label="Report of the day", lines=4,
                                                      placeholder="Complaints, examination, findings, plan…")
                                with gr.Accordion("More clinical details (optional)", open=False):
                                    a_compl = gr.Textbox(label="Primary complaint", lines=2)
                                    a_hist = gr.Textbox(label="Past history / prior workups", lines=2)
                                    with gr.Row():
                                        a_med = gr.Textbox(label="Current medication")
                                        a_all = gr.Textbox(label="Allergies")
                                    a_fam = gr.Textbox(label="Family history")
                                    a_notes = gr.Textbox(label="Doctor notes", lines=2)
                                a_btn = gr.Button("Save patient", variant="primary")
                                a_msg = gr.Markdown()
                            with gr.Accordion("🗑 Delete selected patient", open=False):
                                gr.HTML('<div class="muted small"><b>This cannot be undone.</b> It removes the '
                                        'selected patient\'s details, visit reports and all stored MRI scans '
                                        '(images included) from this computer. Past doctor decisions stay in '
                                        'the audit log (reviews.jsonl) without the patient\'s name.</div>')
                                d_confirm = gr.Textbox(label="Type the patient ID to confirm (e.g. PT-0003)", max_lines=1)
                                d_btn = gr.Button("Delete patient permanently", variant="stop")
                                d_msg = gr.Markdown()
                # ---- analysis
                with gr.Column(visible=False) as p_ana:
                    an_header = gr.HTML('<div class="card"><b>No scan open yet.</b> To run the AI: go to '
                                        '<b>Patients</b> → select a patient → upload MRI images → '
                                        '<b>Run Neuroassist AI →</b>. Or click a scan row in the Dashboard '
                                        'or in a patient\'s timeline.</div>')
                    an_summary = gr.HTML()
                    with gr.Row():
                        with gr.Column(scale=5):
                            an_view = gr.Image(label="MRI scan viewer: where to look (red = strongest region)",
                                               height=430, interactive=False)
                            an_heat = gr.Checkbox(label="Show raw heat map (Grad-CAM)", value=False)
                            an_gallery = gr.Gallery(label="Slices (🚩 flagged · score)", columns=6, height=170,
                                                    allow_preview=False, object_fit="contain")
                        with gr.Column(scale=5):
                            an_find = gr.HTML()
                            with gr.Accordion("3 most similar training scans", open=False):
                                an_sim = gr.Image(show_label=False, interactive=False, height=200)
                            an_draft_btn = gr.Button("✎ Draft note (local AI)")
                            an_draft = gr.Markdown()
                            gr.Markdown("#### Doctor verification & clinical impression")
                            an_note = gr.Textbox(label="Doctor review & clinical impression (edit the draft)", lines=6)
                            with gr.Row():
                                b_conf = gr.Button("✔ Verify & confirm flag", variant="stop")
                                b_fp = gr.Button("✖ Mark as false positive")
                            with gr.Row():
                                b_norm = gr.Button("✓ Verify: no abnormality")
                                b_uns = gr.Button("? Unsure: needs full study")
                            an_status = gr.Markdown()
                # ---- compare
                with gr.Column(visible=False) as p_cmp:
                    gr.Markdown("### Past vs present: patient history\nEvery scan of the patient from first to latest, "
                                "as a graph and a table. Below, pick any two scans to compare side by side.")
                    c_pat = gr.Dropdown(label="Patient", choices=[])
                    h_plot = gr.Image(show_label=False, interactive=False, height=380,
                                      buttons=["download", "fullscreen"])
                    gr.Markdown("<small>Top score = AI abnormality score of the scan's most suspicious slice · "
                                "Change = vs the previous scan · Area = highlighted area (where the AI looked, "
                                "not tumor size) · click a row to open that scan.</small>")
                    h_table = gr.Dataframe(interactive=False, wrap=True,
                                           column_widths=["9%", "5%", "11%", "5%", "6%", "7%", "11%", "9%", "6%",
                                                          "7%", "7%", "10%", "7%"])
                    gr.Markdown("#### Compare two scans side by side")
                    with gr.Row():
                        c_prev = gr.Dropdown(label="Previous scan", choices=[])
                        c_cur = gr.Dropdown(label="Current scan", choices=[])
                    with gr.Row():
                        c_prev_sl = gr.Dropdown(label="Previous scan slice", choices=[("Most suspicious", -1)], value=-1)
                        c_cur_sl = gr.Dropdown(label="Current scan slice", choices=[("Most suspicious", -1)], value=-1)
                        c_btn = gr.Button("Compare", variant="primary")
                    with gr.Row():
                        c_img1 = gr.Image(label="Previous scan", height=400, interactive=False)
                        c_img2 = gr.Image(label="Current scan", height=400, interactive=False)
                    c_out = gr.HTML()
                # ---- reports
                with gr.Column(visible=False) as p_rep:
                    with gr.Row():
                        r_pat = gr.Dropdown(label="Patient", choices=[], scale=3)
                        r_btn = gr.Button("Generate patient summary report", variant="primary", scale=1)
                        r_dl = gr.DownloadButton("⬇ Download report (.html)", visible=False, scale=1)
                    r_prev = gr.HTML()
                    with gr.Accordion("How well the AI works (evaluation on the held-out test split)", open=False):
                        r_eval = gr.Markdown()
                        if (ART / "flag_eval.png").exists():
                            gr.Image(str(ART / "flag_eval.png"), label="ROC · confusion · calibration", interactive=False)
                    with gr.Accordion("What the AI cannot do (limitations)", open=False):
                        gr.Markdown(app.LIMITATIONS + "\n- **Patient records** are typed in by the doctor and stored "
                                    "only on this computer. The AI does not read them.\n- **Past vs present** compares "
                                    "two AI results; it does not register the scans or measure growth.")
                gr.HTML('<div class="muted small" style="margin-top:18px">Every flag and draft is an AI suggestion. '
                        'The radiologist makes the call. Research prototype trained only on the open dataset; '
                        'not a medical device.</div>')

        pages = [p_dash, p_pat, p_ana, p_cmp, p_rep]

        # ------------------------------------------------ helpers returning UI updates
        def go(i):
            return ([gr.update(visible=j == i) for j in range(len(pages))] +
                    [gr.update(variant="primary" if j == i else "secondary") for j in range(len(nav))] +
                    [f'<div class="topbar"><div class="crumb">Portal / <b>{NAV[i]}</b></div>'
                     f'<div class="muted">📅 {dt.date.today():%b %d, %Y}</div></div>'])

        NAV_OUT = pages + nav + [topbar]

        def refresh_lists(u, pid=None):
            db = load_db()
            ch = patient_choices(db, u)
            return [gr.update(choices=ch, value=pid) for _ in range(3)]

        LISTS = [pat_dd, c_pat, r_pat]

        def dash_data(u):
            return dashboard_html(u), pending_df(u)

        ENTER_OUT = [user, login_page, main_page, l_msg, doctor_html, dash_html, dash_table, pat_table] + NAV_OUT + LISTS

        def enter(d):
            """Open the portal for a logged-in doctor."""
            doc = (f'<div class="doctor">👩‍⚕️ <b>{E(d["name"])}</b><br><span class="muted small">'
                   f'{E(d["role"])} · {E(d["username"])}</span></div>')
            dh, dt_ = dash_data(d)
            db = load_db()  # open on this doctor's patient with the most recent scan (or newest patient)
            recent = sorted(my_scans(db, d), key=lambda s: (s["date"], s["id"]))
            mine = sorted(p["id"] for p in my_patients(db, d))
            pid = recent[-1]["patient_id"] if recent else (mine[-1] if mine else None)
            return [d, gr.update(visible=False), gr.update(visible=True), "", doc, dh, dt_, patients_df(db, d)] + \
                go(0) + refresh_lists(d, pid)

        def do_login(u, pw):
            d = check_login(u, pw)
            if not d:
                return [None, gr.update(), gr.update(), "❌ Wrong email/phone/Doctor ID or password."] + \
                       [gr.update()] * (len(ENTER_OUT) - 4)
            return enter(d)

        l_btn.click(do_login, [l_user, l_pw], ENTER_OUT, api_name=False)
        l_pw.submit(do_login, [l_user, l_pw], ENTER_OUT, api_name=False)

        def do_send(name, email, phone, hosp, role, pw, pw2, channel):
            try:
                token, msg = start_signup(name, email, phone, hosp, role, pw, pw2, channel)
            except ValueError as e:
                return None, f'<div class="card" style="color:#b3261e">❌ {E(str(e))}</div>'
            except Exception as e:  # SMTP / SMS provider error
                return None, f'<div class="card" style="color:#b3261e">❌ Could not send the code ({E(type(e).__name__)}). Check the email/SMS settings.</div>'
            return token, f'<div class="card">{msg}</div>'
        s_send.click(do_send, [s_name, s_email, s_phone, s_hosp, s_role, s_pw, s_pw2, s_channel], [s_token, s_info],
                     api_name=False)

        def do_verify(token, code):
            try:
                d = verify_signup(token, code)
            except ValueError as e:
                return [f"❌ {e}"] + [gr.update()] * len(ENTER_OUT) + [gr.update(), gr.update()]
            return ["✅ Account verified and created."] + enter(d) + [None, ""]
        s_verify.click(do_verify, [s_token, s_code], [s_msg] + ENTER_OUT + [s_token, s_code], api_name=False)

        def do_logout():
            return [None, None, None, gr.update(visible=True), gr.update(visible=False), "", ""] + \
                [gr.update(choices=[], value=None)] * 3 + [None, "", None, ""]
        logout.click(do_logout, None, [user, ctx, sel_pid, login_page, main_page, l_pw, l_msg] + LISTS +
                     [pat_table, pat_card, pat_timeline, dash_html], api_name=False)

        def nav_click(i):
            def f(u, pid):
                need(u)
                extra = list(dash_data(u)) if i == 0 else [gr.update(), gr.update()]
                extra.append(app.load_metrics() if i == 4 else gr.update())
                # Compare / Reports open on the patient last viewed; Patients shows fresh status
                extra.append(gr.update(value=pid) if i == 3 and pid else gr.update())
                extra.append(gr.update(value=pid) if i == 4 and pid else gr.update())
                extra += list(cmp_patient(u, pid)) if i == 3 and pid else [gr.update(), gr.update()]
                extra += list(history_view(u, pid)) if i == 3 and pid else [gr.update(), gr.update()]
                if i == 1 and pid:
                    db = load_db()
                    extra += [patient_card(db, pid), timeline_df(db, pid)]
                else:
                    extra += [gr.update(), gr.update()]
                return go(i) + extra
            return f
        for i, b in enumerate(nav):
            b.click(nav_click(i), [user, sel_pid], NAV_OUT + [dash_html, dash_table, r_eval, c_pat, r_pat, c_prev, c_cur,
                                                               h_plot, h_table, pat_card, pat_timeline], api_name=False)
        dash_refresh.click(lambda u: (need(u), *dash_data(u))[1:], user, [dash_html, dash_table], api_name=False)

        # ---- patients
        def show_patient(u, pid):
            need(u)
            db = load_db()
            if pid:
                own_patient(db, u, pid)
            return pid, patient_card(db, pid), timeline_df(db, pid)
        pat_dd.change(show_patient, [user, pat_dd], [sel_pid, pat_card, pat_timeline], api_name=False)

        def show_scans(u, pid):
            if not u or not pid:
                return []
            db = load_db()
            own_patient(db, u, pid)
            return [(f, c) for f, c, _ in scans_on_file(db, pid)]
        pat_timeline.change(show_scans, [user, sel_pid], pat_scans, api_name=False)

        def open_from_gallery(u, pid, evt: gr.SelectData):
            need(u)
            items = scans_on_file(load_db(), pid) if pid else []
            if not items or evt.index >= len(items):
                return [gr.update()] * (1 + len(ANA_OUT) + len(NAV_OUT))
            return open_scan(u, items[evt.index][2])

        def search(u, q):
            need(u)
            db = load_db()
            return patients_df(db, u, q)
        pat_search.change(search, [user, pat_search], pat_table, api_name=False)
        nav[1].click(lambda u: patients_df(load_db(), u) if u else None, user, pat_table, api_name=False)

        def pick_from_table(u, df, evt: gr.SelectData):
            need(u)
            return gr.update(value=df.iloc[evt.index[0]]["ID"])
        pat_table.select(pick_from_table, [user, pat_table], pat_dd, api_name=False)

        def do_visit(u, pid, d, tm, rep_):
            need(u)
            if not pid:
                return "❌ Select a patient first.", gr.update(), gr.update(), gr.update(), gr.update()
            try:
                add_visit(u, pid, d, tm, rep_)
            except (ValueError, PermissionError) as e:
                return f"❌ {e}", gr.update(), gr.update(), gr.update(), gr.update()
            db = load_db()
            return (f"✅ Visit report saved for {E(db['patients'][pid]['name'])}.", patient_card(db, pid),
                    timeline_df(db, pid), "", patients_df(db, u))
        v_btn.click(do_visit, [user, sel_pid, v_date, v_time, v_report], [v_msg, pat_card, pat_timeline, v_report, pat_table],
                    api_name=False)

        def do_add(u, *vals):
            need(u)
            try:
                pid = add_patient(u, *vals)
            except ValueError as e:
                return [f"❌ {e}"] + [gr.update()] * (3 + len(LISTS) + 1 + 11)
            db = load_db()
            return [f"✅ Saved **{pid}**. You can now upload a scan or add more visit reports."] + \
                [pid, patient_card(db, pid), timeline_df(db, pid)] + refresh_lists(u, pid) + [patients_df(db, u)] + \
                ["", "", None, "", ""] + [""] * 6  # clear the form
        A_FORM = [a_name, a_age, a_sex, a_phone, a_vdate, a_vtime, a_report, a_compl, a_hist, a_med, a_all, a_fam, a_notes]
        CLEAR = [a_name, a_age, a_sex, a_phone, a_report, a_compl, a_hist, a_med, a_all, a_fam, a_notes]
        a_btn.click(do_add, [user] + A_FORM,
                    [a_msg, sel_pid, pat_card, pat_timeline] + LISTS + [pat_table] + CLEAR, api_name=False)

        # ---- analysis rendering
        ANA_OUT = [an_header, an_summary, an_view, an_gallery, an_find, an_sim, an_draft, an_note, an_status]

        def render(scan_id, idx, show_heat):
            db = load_db()
            scan = db["scans"][scan_id]
            p = db["patients"].get(scan["patient_id"])
            r, heat, marked = slice_analysis(scan, idx)
            head = patient_header(p, status_pill(scan["status"]) + pill(scan["label"], "blue") +
                                  pill(f"Slice {idx + 1}/{len(scan['slices'])}", "grey"))
            note = scan["doctor_note"] or ""
            st = (f"Last decision: **{scan['status']}** by {scan['decided_by']} ({scan['decided_at']})"
                  if scan["decided_by"] else "")
            return [head, scan_summary_html(scan), heat if show_heat else marked, gallery_items(scan),
                    finding_card(r), app.similar_strip(r["familiarity"]), "", note, st]

        def open_scan(u, scan_id, idx=None):
            need(u)
            db = load_db()
            scan = db["scans"][scan_id]
            own_patient(db, u, scan["patient_id"])
            idx = top_slice(scan) if idx is None else idx
            return [{"scan_id": scan_id, "idx": idx, "draft": None}] + render(scan_id, idx, False) + go(2)

        def add_to_tray(u, tray, files):
            need(u)
            if not files:
                return [tray, gr.update(), gr.update(), gr.update()]
            tray = tray_add(tray, files if isinstance(files, list) else [files])
            items, msg = tray_view(tray)
            return [tray, items, msg, None]
        up_files.upload(add_to_tray, [user, up_tray, up_files], [up_tray, up_tray_gal, up_tray_msg, up_files],
                        api_name=False)
        up_phone.upload(add_to_tray, [user, up_tray, up_phone], [up_tray, up_tray_gal, up_tray_msg, up_phone],
                        api_name=False)
        up_cam.input(add_to_tray, [user, up_tray, up_cam], [up_tray, up_tray_gal, up_tray_msg, up_cam], api_name=False)
        up_clear.click(lambda: ([], [], "Tray cleared. Upload files or take photos; they collect here."),
                       None, [up_tray, up_tray_gal, up_tray_msg], api_name=False)

        def do_upload(u, pid, tray, label, date, time):
            need(u)
            keep = [gr.update()] * 3
            try:
                sid, rejected = create_scan(u, pid, tray, label, date, time)
            except (ValueError, PermissionError) as e:
                return [f"❌ {e}"] + keep + [gr.update(), gr.update()] + [gr.update()] * (1 + len(ANA_OUT) + len(NAV_OUT))
            db = load_db()
            n = len(db["scans"][sid]["slices"])
            msg = (f"✅ Scan **{sid}** stored with **{n} slice(s)** and analysed."
                   + (f" Rejected: {'; '.join(rejected)}" if rejected else ""))
            return ([msg, [], [], "No slices added yet. Upload files or take photos; they collect here.",
                     patient_card(db, pid), timeline_df(db, pid)] + open_scan(u, sid))
        up_btn.click(do_upload, [user, sel_pid, up_tray, up_label, up_date, up_time],
                     [up_msg, up_tray, up_tray_gal, up_tray_msg, pat_card, pat_timeline, ctx] + ANA_OUT + NAV_OUT,
                     api_name=False)

        def timeline_open(u, df, evt: gr.SelectData):
            sid = df.iloc[evt.index[0]]["Scan"]
            if not sid:  # a visit row: nothing to open
                return [gr.update()] * (1 + len(ANA_OUT) + len(NAV_OUT))
            return open_scan(u, sid)
        pat_timeline.select(timeline_open, [user, pat_timeline], [ctx] + ANA_OUT + NAV_OUT, api_name=False)
        pat_scans.select(open_from_gallery, [user, sel_pid], [ctx] + ANA_OUT + NAV_OUT, api_name=False)

        def do_delete(u, pid, confirm, c):
            need(u)
            keep = [gr.update()] * (6 + len(LISTS) + 2)
            if not pid:
                return ["❌ Select a patient first."] + keep
            try:
                name, n = delete_patient(u, pid, confirm)
            except (ValueError, PermissionError) as e:
                return [f"❌ {e}"] + keep
            db = load_db()
            # if the open analysis belonged to this patient, close it
            c = None if (c and c.get("scan_id") and c["scan_id"] not in db["scans"]) else c
            return ([f"✅ Deleted **{E(name)}** ({pid}) and {n} stored scan(s)."] +
                    [None, patient_card(db, None), timeline_df(db, None), [], patients_df(db, u), ""] +
                    refresh_lists(u, None) + [c, dashboard_html(u)])
        d_btn.click(do_delete, [user, sel_pid, d_confirm, ctx],
                    [d_msg, sel_pid, pat_card, pat_timeline, pat_scans, pat_table, d_confirm] + LISTS + [ctx, dash_html],
                    api_name=False)
        dash_table.select(timeline_open, [user, dash_table], [ctx] + ANA_OUT + NAV_OUT, api_name=False)

        def pick_slice(u, c, show_heat, evt: gr.SelectData):
            need(u)
            if not c or not c.get("scan_id"):
                return [c] + [gr.update()] * len(ANA_OUT)
            c = {**c, "idx": evt.index, "draft": None}
            return [c] + render(c["scan_id"], c["idx"], show_heat)
        an_gallery.select(pick_slice, [user, ctx, an_heat], [ctx] + ANA_OUT, api_name=False)

        def toggle_heat(u, c, show_heat):
            if not u or not c:
                return gr.update()
            if c.get("scan_id"):
                r, heat, marked = slice_analysis(load_db()["scans"][c["scan_id"]], c["idx"])
            else:
                r, heat, marked = c["quick"]
            return heat if show_heat else marked
        an_heat.change(toggle_heat, [user, ctx, an_heat], an_view, api_name=False)

        # open-dataset worklist (no patient)
        w_btn.click(lambda u, n, s: (need(u), *app.worklist(n, s))[1:], [user, w_n, w_seed], [w_table, w_ids, w_info],
                    api_name=False)

        def worklist_open(u, df, ids, evt: gr.SelectData):
            need(u)
            path = ids[df.iloc[evt.index[0]]["slice_id"]]
            img = Image.open(app.ROOT / path).convert("RGB")
            r, heat, marked = pipeline.analyze_report(img)
            c = {"scan_id": None, "idx": 0, "draft": None, "quick": (r, heat, marked), "path": path}
            head = f'<div class="card ph"><span class="pname">Open-dataset slice {E(app.slice_id(path))}</span> ' \
                   f'<span class="muted">held-out test split · no patient attached</span></div>'
            return [c, head, "", marked, [], finding_card(r), app.similar_strip(r["familiarity"]), "", "", ""] + go(2)
        w_table.select(worklist_open, [user, w_table, w_ids], [ctx] + ANA_OUT + NAV_OUT, api_name=False)

        def current_result(c):
            if c.get("scan_id"):
                return slice_analysis(load_db()["scans"][c["scan_id"]], c["idx"])[0]
            return c["quick"][0]

        def do_draft(u, c):
            need(u)
            if not c:
                return c, "Open a scan first.", gr.update()
            shown, editable = app.make_draft(True, {"result": current_result(c)})
            c = {**c, "draft": editable}
            return c, shown, editable.replace("**", "")  # plain text in the editable box
        an_draft_btn.click(do_draft, [user, ctx], [ctx, an_draft, an_note], api_name=False)

        def decide(key):
            def f(u, c, note):
                need(u)
                if not c:
                    return "Open a scan first.", gr.update(), gr.update()
                if not c.get("scan_id"):  # worklist slice: same log as the classic app
                    msg = app.save_review({"path": c["path"], "result": current_result(c), "draft": c.get("draft")},
                                          DECISIONS[key], note, f"portal ({u['username']})")
                    return f"✅ {msg}", gr.update(), gr.update()
                scan = save_decision(u, c["scan_id"], key, note, c["idx"], c.get("draft"))
                db = load_db()
                head = patient_header(db["patients"].get(scan["patient_id"]),
                                      status_pill(scan["status"]) + pill(scan["label"], "blue"))
                return (f"✅ Saved **{scan['status']}** by {u['name']} at {scan['decided_at']}. "
                        f"Recorded in the patient timeline and {app.REVIEWS.name}."), head, scan_summary_html(scan)
            return f
        for b, k in ((b_conf, "confirm"), (b_fp, "false_pos"), (b_norm, "normal"), (b_uns, "unsure")):
            b.click(decide(k), [user, ctx, an_note], [an_status, an_header, an_summary], api_name=False)

        # ---- compare
        def scan_choices(pid):
            db = load_db()
            return [(f"{s['date']} · {s['label']} · {scan_ai_result(s)}", s["id"]) for s in patient_scans(db, pid)]

        def cmp_patient(u, pid):
            need(u)
            if pid:
                own_patient(load_db(), u, pid)
            ch = scan_choices(pid) if pid else []
            prev = ch[-2][1] if len(ch) >= 2 else (ch[0][1] if ch else None)
            cur = ch[-1][1] if ch else None
            return gr.update(choices=ch, value=prev), gr.update(choices=ch, value=cur)
        c_pat.change(cmp_patient, [user, c_pat], [c_prev, c_cur], api_name=False)

        def history_view(u, pid):
            need(u)
            db = load_db()
            if not pid:
                return None, pd.DataFrame(columns=HIST_COLS)
            own_patient(db, u, pid)
            return history_chart(db, pid), history_df(db, pid)
        c_pat.change(history_view, [user, c_pat], [h_plot, h_table], api_name=False)

        def history_open(u, df, evt: gr.SelectData):
            return timeline_open(u, df, evt)
        h_table.select(history_open, [user, h_table], [ctx] + ANA_OUT + NAV_OUT, api_name=False)

        def slice_choices(sid):
            if not sid:
                return gr.update(choices=[("Most suspicious", -1)], value=-1)
            n = len(load_db()["scans"][sid]["slices"])
            return gr.update(choices=[("Most suspicious", -1)] + [(f"Slice {i + 1}", i) for i in range(n)], value=-1)
        c_prev.change(slice_choices, c_prev, c_prev_sl, api_name=False)
        c_cur.change(slice_choices, c_cur, c_cur_sl, api_name=False)

        def do_compare(u, a, b, ia, ib):
            need(u)
            if not a or not b:
                return None, None, '<div class="card">Pick a patient with at least one scan.</div>'
            db = load_db()
            out = []
            for sid, i in ((a, ia), (b, ib)):
                s = db["scans"][sid]
                own_patient(db, u, s["patient_id"])
                i = top_slice(s) if i in (None, -1) else int(i)
                r, heat, marked = slice_analysis(s, i)
                out.append((s, i, r, marked))
            return out[0][3], out[1][3], compare_html(out[0], out[1])
        c_btn.click(do_compare, [user, c_prev, c_cur, c_prev_sl, c_cur_sl], [c_img1, c_img2, c_out], api_name=False)

        # ---- reports
        def do_report(u, pid):
            need(u)
            if not pid:
                return '<div class="card">Select a patient.</div>', gr.update(visible=False)
            doc, path = build_report(pid, u)
            body = re.search(r"<body>(.*)</body>", doc, re.S).group(1)
            return f'<div class="card">{body}</div>', gr.update(value=str(path), visible=True)
        r_btn.click(do_report, [user, r_pat], [r_prev, r_dl], api_name=False)
    return demo


def compare_html(a, b):
    (sa, ia, ra, _), (sb, ib, rb, _) = a, b

    def area(r):
        return r["localization"][0]["area_frac_of_head"] if r["flagged"] and r["localization"] else None

    def fmt_area(r):
        x = area(r)
        return "— (not flagged)" if x is None else f"≈{x:.0%} of head"
    d = rb["p_abnormal"] - ra["p_abnormal"]
    if ra["flagged"] == rb["flagged"]:
        trend = (f"Both scans {'flagged' if rb['flagged'] else 'not flagged'}. "
                 f"Abnormality score {'rose' if d > 0.02 else 'fell' if d < -0.02 else 'stayed about the same'} "
                 f"({ra['p_abnormal']:.2f} → {rb['p_abnormal']:.2f}).")
    else:
        trend = (f"The flag <b>changed</b>: previous {'flagged' if ra['flagged'] else 'not flagged'}, "
                 f"current {'flagged' if rb['flagged'] else 'not flagged'} ({ra['p_abnormal']:.2f} → {rb['p_abnormal']:.2f}).")

    def row(k, x, y):
        return f"<tr><th>{k}</th><td>{x}</td><td>{y}</td></tr>"
    so = lambda r: "—" if not r["second_opinion"] else ("agrees" if r["second_opinion"]["flagged"] == r["flagged"] else "⚠️ disagrees")
    return ('<div class="card"><div class="ctitle">Comparison</div>'
            f'<p>{trend}</p><table style="width:100%">'
            f"<tr><th></th><th>Previous · {E(sa['date'])} · slice {ia + 1}</th><th>Current · {E(sb['date'])} · slice {ib + 1}</th></tr>"
            + row("AI result", "🚩 flagged" if ra["flagged"] else "not flagged", "🚩 flagged" if rb["flagged"] else "not flagged")
            + row("Abnormality score", f"{ra['p_abnormal']:.3f}", f"{rb['p_abnormal']:.3f}")
            + row("Pattern guess", E(ra["most_likely_pattern"]) if ra["flagged"] else "—", E(rb["most_likely_pattern"]) if rb["flagged"] else "—")
            + row("Highlighted area (AI attention)", fmt_area(ra), fmt_area(rb))
            + row("Second AI", so(ra), so(rb))
            + row("Confidence", ra["confidence"]["level"], rb["confidence"]["level"])
            + row("Doctor status", E(sa["status"]), E(sb["status"]))
            + "</table><div class='muted small'>The two slices are not aligned (no registration) and may not be at the "
              "same level. Score and highlighted area are AI outputs, <b>not tumor size or growth</b>. "
              "The radiologist judges any change.</div></div>")


# Phones: make the "Open phone camera" button open the rear camera directly (capture attribute).
# Works over plain http too, because it uses the phone's camera app, not the browser's live camera API.
PHONE_CAMERA_JS = """<script>
(function () {
  function fix() {
    var els = Array.from(document.querySelectorAll('input[type=file][data-testid*="Open phone camera"]'));
    var b = document.getElementById('phone_cam');
    if (b && b.previousElementSibling && b.previousElementSibling.type === 'file') els.push(b.previousElementSibling);
    els.forEach(function (el) {
      if (el.getAttribute('capture') !== 'environment') { el.setAttribute('capture', 'environment'); el.setAttribute('accept', 'image/*'); }
    });
  }
  new MutationObserver(fix).observe(document.documentElement, {childList: true, subtree: true});
  document.addEventListener('DOMContentLoaded', fix);
})();
</script>"""

demo = build()

if __name__ == "__main__":
    ssl = {}
    if os.environ.get("SSL_CERT") and os.environ.get("SSL_KEY"):  # HTTPS=1 in run_demo.sh: camera works over Wi-Fi
        ssl = dict(ssl_certfile=os.environ["SSL_CERT"], ssl_keyfile=os.environ["SSL_KEY"], ssl_verify=False)
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", "7860")), css=CSS, head=PHONE_CAMERA_JS,
                theme=gr.themes.Soft(primary_hue="blue"), allowed_paths=[str(PORTAL)], **ssl)
