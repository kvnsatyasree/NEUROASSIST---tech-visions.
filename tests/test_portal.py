"""Doctor-portal tests: login, patients, scan upload + analysis, verification, compare, report, competition rules.

Run:  cd mri_assistant && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q -p no:cacheprovider tests/test_portal.py
All records are written to a temporary folder, never to artifacts/portal/.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.environ["TEST_MODE"] = "0"
os.environ.pop("ALLOW_EXTERNAL", None)

import app  # noqa: E402
import portal  # noqa: E402

ROOT = HERE.parent
EVID = HERE / "artifacts" / "test_evidence"
EVID.mkdir(parents=True, exist_ok=True)
PREDS = pd.read_csv(HERE / "artifacts" / "preds_test.csv")
USER = {"username": "tester", "name": "Dr Test", "role": "Radiologist"}
OTHER = {"username": "other@hospital.org", "name": "Dr Other", "role": "Radiologist"}


@pytest.fixture(autouse=True)
def tmp_portal(tmp_path, monkeypatch):
    for name, sub in (("DB", "db.json"), ("DOCTORS", "doctors.json"), ("SCANS", "scans"), ("REPORTS", "reports")):
        monkeypatch.setattr(portal, name, tmp_path / sub)
    (tmp_path / "scans").mkdir()
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(app, "REVIEWS", tmp_path / "reviews.jsonl")
    portal._CACHE.clear()
    yield tmp_path


def save_slices(tmp, paths):
    out = []
    for i, p in enumerate(paths):
        f = tmp / f"upload_{i}.jpg"
        Image.open(ROOT / p).save(f)
        out.append(str(f))
    return out


def test_p1_login_hashes_and_rejects_wrong_password():
    portal.add_doctor("Asha", "s3cret!", "Dr Asha", "Neuro-radiologist")
    stored = json.loads(portal.DOCTORS.read_text())["asha"]
    assert "s3cret!" not in json.dumps(stored) and len(stored["hash"]) == 64
    assert portal.check_login("asha", "s3cret!")["name"] == "Dr Asha"
    assert portal.check_login("ASHA ", "s3cret!") is not None
    assert portal.check_login("asha", "wrong") is None and portal.check_login("nobody", "x") is None
    with pytest.raises(Exception):
        portal.need(None)  # every portal action requires a logged-in doctor


def test_p2_patient_scan_analysis_decision_compare_report(tmp_portal):
    pid = portal.add_patient(USER, "Test Patient <script>", "42", "Female", "+919876543210", "2026-12-23", "10:30",
                             "Headache for 3 weeks. Plan: MRI brain.")
    with pytest.raises(ValueError):
        portal.add_patient(USER, "  ", "", "", "")
    tum = PREDS[(PREDS.flagged == 1) & (PREDS.label == "meningioma")].path.iloc[:2].tolist()
    nor = PREDS[(PREDS.flagged == 0) & (PREDS.label == "notumor")].path.iloc[:2].tolist()
    # previous scan: normal slices; current scan: two normal + two tumor slices
    s1, rej1 = portal.create_scan(USER, pid, save_slices(tmp_portal, nor), "Axial T2", "2026-06-01")
    s2, rej2 = portal.create_scan(USER, pid, save_slices(tmp_portal, nor + tum), "Axial T2", "2026-12-23")
    assert not rej1 and not rej2
    db = portal.load_db()
    scan = db["scans"][s2]
    assert len(scan["slices"]) == 4 and scan["status"] == portal.PENDING
    assert sum(s["ai"]["flagged"] for s in scan["slices"]) == 2
    assert portal.top_slice(scan) in (2, 3) and "Flagged 2/4" in portal.scan_ai_result(scan)
    assert db["scans"][s1]["slices"][0]["ai"]["flagged"] is False
    # analysis card: honest wording, no measurements
    r, heat, marked = portal.slice_analysis(scan, portal.top_slice(scan))
    card = portal.finding_card(r)
    assert "FLAGGED FOR REVIEW" in card and "not a lesion measurement" in card and "radiologist decides" in card
    assert not any(w in card.lower() for w in (" cm", " mm", "cm³", "volume:", "midline shift:"))
    marked.save(EVID / "portal_analysis_marked.jpg")
    # patient name is HTML-escaped everywhere it is shown
    assert "<script>" not in portal.patient_card(db, pid) and "&lt;script&gt;" in portal.patient_card(db, pid)
    # timeline + dashboard
    tl = portal.timeline_df(db, pid)
    assert [s for s in tl.Scan if s] == [s2, s1] and "🏥 Hospital visit" in tl.Type.tolist()
    assert s2 in portal.pending_df(USER).Scan.tolist()
    # doctor verification is saved to the scan and to reviews.jsonl
    portal.save_decision(USER, s2, "confirm", "Doctor note: AUTOMATED TEST", portal.top_slice(scan), "draft text")
    db = portal.load_db()
    assert db["scans"][s2]["status"] == portal.DECISIONS["confirm"] and db["scans"][s2]["decided_by"] == "Dr Test"
    rec = json.loads(app.REVIEWS.read_text().strip().splitlines()[-1])
    assert rec["scan_id"] == s2 and rec["radiologist_decision"] == portal.DECISIONS["confirm"]
    assert rec["final_note"] == "Doctor note: AUTOMATED TEST" and rec["model"]["flagged"]
    assert s2 not in portal.pending_df(USER).Scan.tolist()
    # compare previous vs current
    a = (db["scans"][s1], 0, portal.slice_analysis(db["scans"][s1], 0)[0], None)
    t = portal.top_slice(db["scans"][s2])
    b = (db["scans"][s2], t, portal.slice_analysis(db["scans"][s2], t)[0], None)
    cmp = portal.compare_html(a, b)
    assert "changed" in cmp and "not tumor size or growth" in cmp
    (EVID / "portal_compare.html").write_text(cmp)
    # report
    doc, path = portal.build_report(pid, USER)
    assert path.exists() and "Doctor note: AUTOMATED TEST" in doc and "data:image/jpeg;base64," in doc
    assert "<script>" not in doc and "does not diagnose" in doc and "Headache for 3 weeks" in doc
    (EVID / "portal_report.html").write_text(doc)


def test_p3_non_dataset_upload_rejected_and_label_never_shown(tmp_portal):
    pid = portal.add_patient(USER, "P", "", "", "")
    rng = np.random.default_rng(0)
    f = tmp_portal / "foreign.png"
    Image.fromarray(rng.integers(0, 255, (512, 512), dtype=np.uint8)).save(f)
    with pytest.raises(ValueError, match="open dataset"):
        portal.create_scan(USER, pid, [str(f)], "x", "2026-12-23")
    assert portal.load_db()["scans"] == {}
    # dataset labels and file paths never reach the screens
    p = PREDS[PREDS.flagged == 1].path.iloc[0]
    sid, _ = portal.create_scan(USER, pid, save_slices(tmp_portal, [p]), "x", "2026-12-23")
    scan = portal.load_db()["scans"][sid]
    shown = portal.scan_summary_html(scan) + portal.timeline_df(portal.load_db(), pid).to_string() + \
        str(portal.gallery_items(scan)) + portal.pending_df(USER).to_string()
    for w in ("Training/", "Tr-", PREDS.set_index("path").label[p] + "/"):
        assert w not in shown


def test_p4_zip_upload_and_ui_builds(tmp_portal):
    import zipfile
    pid = portal.add_patient(USER, "Zip", "", "", "")
    paths = PREDS.path.iloc[:3].tolist()
    z = tmp_portal / "study.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for i, f in enumerate(save_slices(tmp_portal, paths)):
            zf.write(f, f"study/slice_{i}.jpg")
    sid, _ = portal.create_scan(USER, pid, [str(z)], "zip", "2026-12-23")
    assert len(portal.load_db()["scans"][sid]["slices"]) == 3
    cfg = portal.demo.get_config_file()
    labels = {c.get("props", {}).get("label") for c in cfg["components"]}
    for l in ("Email, phone or Doctor ID", "Password", "Email *", "6-digit verification code", "Select patient",
              "Patient phone number", "Hospital visit date", "Visit time", "Report of the day", "Previous scan", "Current scan",
              "Doctor review & clinical impression (edit the draft)"):
        assert l in labels, l


# ---------------------------------------------------------------- sign-up with verification code
def capture(monkeypatch):
    sent = []
    monkeypatch.setattr(portal.notify, "send_email", lambda to, subj, body: sent.append(("email", to, body)) or "sent")
    monkeypatch.setattr(portal.notify, "send_sms", lambda to, body: sent.append(("sms", to, body)) or "sent")
    return sent


def code_of(sent):
    import re
    return re.search(r"\b(\d{6})\b", sent[-1][2]).group(1)


def test_p5_signup_email_and_phone_verification(monkeypatch):
    sent = capture(monkeypatch)
    args = ("Dr Asha Rao", "Asha@Hospital.org", "+91 98765 43210", "City Hospital", "Radiologist", "pass1234", "pass1234")
    for bad, msg in (((("",) + args[1:]), "name"), (args[:1] + ("not-an-email",) + args[2:], "email"),
                     (args[:2] + ("12",) + args[3:], "phone"), (args[:5] + ("short", "short"), "8 characters"),
                     (args[:6] + ("different1",), "match")):
        with pytest.raises(ValueError, match=msg):
            portal.start_signup(*bad, "email")
    token, msg = portal.start_signup(*args, "email")
    assert sent[-1][0] == "email" and sent[-1][1] == "asha@hospital.org" and "sent" in msg
    code = code_of(sent)
    assert code not in json.dumps({k: v for k, v in portal._PENDING[token].items()})  # code stored only as a hash
    wrong = "000000" if code != "000000" else "111111"
    with pytest.raises(ValueError, match="Wrong code"):
        portal.verify_signup(token, wrong)
    d = portal.verify_signup(token, code)
    assert d["username"] == "asha@hospital.org" and d["hospital"] == "City Hospital"
    stored = json.loads(portal.DOCTORS.read_text())["asha@hospital.org"]
    assert stored["verified_via"] == "email" and "pass1234" not in json.dumps(stored)
    # log in with email or phone
    assert portal.check_login("asha@hospital.org", "pass1234")["name"] == "Dr Asha Rao"
    assert portal.check_login("+919876543210", "pass1234") is not None
    assert portal.check_login("asha@hospital.org", "wrong") is None
    # the same email or phone cannot sign up twice
    with pytest.raises(ValueError, match="already exists"):
        portal.start_signup("X", "asha@hospital.org", "", "", "", "pass1234", "pass1234", "email")
    with pytest.raises(ValueError, match="already exists"):
        portal.start_signup("X", "x@y.org", "+919876543210", "", "", "pass1234", "pass1234", "phone")
    # SMS verification, expiry and attempt limit
    token, _ = portal.start_signup("Dr B", "b@y.org", "+14155550100", "", "", "pass1234", "pass1234", "phone")
    assert sent[-1][0] == "sms" and sent[-1][1] == "+14155550100"
    portal._PENDING[token]["expires"] = 0
    with pytest.raises(ValueError, match="expired"):
        portal.verify_signup(token, code_of(sent))
    token, _ = portal.start_signup("Dr B", "b@y.org", "+14155550100", "", "", "pass1234", "pass1234", "phone")
    good = code_of(sent)
    for _ in range(portal.OTP_MAX_TRIES):
        with pytest.raises(ValueError):
            portal.verify_signup(token, "999999" if good != "999999" else "888888")
    with pytest.raises(ValueError, match="Too many|No sign-up"):
        portal.verify_signup(token, good)


def test_p6_demo_delivery_mode_writes_outbox(monkeypatch, tmp_portal):
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(portal.notify, "OUTBOX", tmp_portal / "outbox.log")
    token, msg = portal.start_signup("Dr C", "c@y.org", "", "", "", "pass1234", "pass1234", "email")
    assert "Demo delivery mode" in msg
    assert "c@y.org" in (tmp_portal / "outbox.log").read_text()


def test_p7_each_doctor_sees_only_own_patients(tmp_portal):
    pa = portal.add_patient(USER, "Mine", "30", "Male", "")
    pb = portal.add_patient(OTHER, "Theirs", "50", "Female", "")
    db = portal.load_db()
    assert [p["id"] for p in portal.my_patients(db, USER)] == [pa]
    assert [v for _, v in portal.patient_choices(db, OTHER)] == [pb]
    assert portal.patients_df(db, USER).Name.tolist() == ["Mine"]
    p = PREDS[PREDS.flagged == 1].path.iloc[0]
    with pytest.raises(PermissionError):
        portal.create_scan(USER, pb, save_slices(tmp_portal, [p]), "x", "2026-12-23")
    sid, _ = portal.create_scan(OTHER, pb, save_slices(tmp_portal, [p]), "x", "2026-12-23")
    assert portal.pending_df(USER).empty and sid in portal.pending_df(OTHER).Scan.tolist()
    with pytest.raises(PermissionError):
        portal.build_report(pb, USER)
    with pytest.raises(PermissionError):
        portal.save_decision(USER, sid, "confirm", "x", 0, None)
    with pytest.raises(PermissionError):
        portal.add_visit(USER, pb, "2026-12-23", "10:00", "x")
    assert "Theirs" not in portal.dashboard_html(USER) and "1</div><div class=\"l\">My patients" in portal.dashboard_html(USER)


def test_p8_visits_with_date_time_and_report(tmp_portal):
    pid = portal.add_patient(USER, "Ravi", "61", "Male", "9876543210", "2026-12-20", "09:15", "First visit: dizziness.")
    portal.add_visit(USER, pid, "2026-12-23", "16:40", "Follow-up: MRI done, awaiting review.")
    for bad in (("23-12-2026", "10:00", "x"), ("2026-02-30", "10:00", "x"), ("2026-12-23", "4pm", "x"), ("2026-12-23", "10:00", " ")):
        with pytest.raises(ValueError):
            portal.add_visit(USER, pid, *bad)
    with pytest.raises(ValueError, match="Age"):
        portal.add_patient(USER, "Bad age", "abc", "", "")
    with pytest.raises(ValueError, match="Phone"):
        portal.add_patient(USER, "Bad phone", "", "", "12ab")
    db = portal.load_db()
    v = portal.visits_of(db["patients"][pid])
    assert [(x["date"], x["time"]) for x in v] == [("2026-12-20", "09:15"), ("2026-12-23", "16:40")]
    card = portal.patient_card(db, pid)
    assert "Report of the day · 2026-12-23 16:40" in card and "Follow-up: MRI done" in card and "9876543210" in card
    tl = portal.timeline_df(db, pid)
    assert tl.Date.tolist()[:2] == ["2026-12-23", "2026-12-20"]
    doc, _ = portal.build_report(pid, USER)
    assert "First visit: dizziness." in doc and "16:40" in doc


def test_p9_history_chart_and_table_past_to_present(tmp_portal):
    pid = portal.add_patient(USER, "History", "40", "Female", "", "2026-01-05", "09:00", "First visit.")
    nor = PREDS[(PREDS.flagged == 0) & (PREDS.label == "notumor")].path.iloc[:2].tolist()
    tum = PREDS[(PREDS.flagged == 1) & (PREDS.label == "glioma")].path.iloc[:1].tolist()
    s1, _ = portal.create_scan(USER, pid, save_slices(tmp_portal, nor), "Axial", "2026-01-10", "10:00")
    s2, _ = portal.create_scan(USER, pid, save_slices(tmp_portal, nor + tum), "Axial", "2026-06-10", "11:30")
    db = portal.load_db()
    h = portal.history_df(db, pid)
    assert h.Scan.tolist() == [s2, s1]                      # newest first
    assert h["Change"].iloc[-1] == "first scan"
    assert "flag changed" in h["Change"].iloc[0] and h["Flagged"].tolist() == [1, 0]
    assert not any(w in h.to_string().lower() for w in (" cm", " mm", "volume", "growth"))
    img = portal.history_chart(db, pid)
    assert img is not None and img.size[0] > 600
    img.save(EVID / "portal_history_chart.png")
    assert portal.history_chart(db, portal.add_patient(USER, "No scans", "", "", "")) is None
    doc, _ = portal.build_report(pid, USER)
    assert "History, past to present" in doc and "flag changed" in doc


def test_p10_scans_stored_with_date_in_patient_details(tmp_portal):
    pid = portal.add_patient(USER, "Stored", "33", "Male", "")
    a = PREDS[(PREDS.flagged == 0) & (PREDS.label == "notumor")].path.iloc[:1].tolist()
    b = PREDS[(PREDS.flagged == 1) & (PREDS.label == "pituitary")].path.iloc[:2].tolist()
    s1, _ = portal.create_scan(USER, pid, save_slices(tmp_portal, a), "Axial T2", "2026-03-01", "08:15")
    s2, _ = portal.create_scan(USER, pid, save_slices(tmp_portal, b), "Axial T1", "2026-11-30", "17:45")
    db = portal.load_db()
    items = portal.scans_on_file(db, pid)
    assert [i[2] for i in items] == [s2, s1]                       # newest first
    assert items[0][1].startswith("2026-11-30 17:45 · Axial T1 · 2 slice(s) · flagged")
    assert items[1][1].startswith("2026-03-01 08:15 · Axial T2 · 1 slice(s) · not flagged")
    for f, _, sid in items:                                         # the image file is kept on disk
        assert Path(f).exists() and Path(f).parent.name == sid
    assert db["scans"][s1]["stored_at"] and db["scans"][s1]["date"] == "2026-03-01"
    with pytest.raises(ValueError):
        portal.create_scan(USER, pid, save_slices(tmp_portal, a), "x", "2026-13-01", "10:00")  # bad date refused


def test_p11_delete_patient_removes_details_scans_and_files(tmp_portal):
    keep = portal.add_patient(USER, "Keep me", "50", "Male", "")
    pid = portal.add_patient(USER, "Delete me", "40", "Female", "+919000000009", "2026-12-01", "10:00", "visit report")
    other = portal.add_patient(OTHER, "Other doctor's", "30", "Male", "")
    p = PREDS.path.iloc[:2].tolist()
    sid, _ = portal.create_scan(USER, pid, save_slices(tmp_portal, p), "Axial", "2026-12-02", "11:00")
    ksid, _ = portal.create_scan(USER, keep, save_slices(tmp_portal, p[:1]), "Axial", "2026-12-02", "11:00")
    portal.slice_analysis(portal.load_db()["scans"][sid], 0)
    assert (portal.SCANS / sid).exists() and any(k[0] == sid for k in portal._CACHE)
    with pytest.raises(ValueError, match="type the patient ID"):
        portal.delete_patient(USER, pid, "wrong")
    with pytest.raises(PermissionError):
        portal.delete_patient(USER, other, other)          # not your patient
    assert portal.delete_patient(USER, pid, pid.lower()) == ("Delete me", 1)
    db = portal.load_db()
    assert pid not in db["patients"] and sid not in db["scans"]
    assert not (portal.SCANS / sid).exists() and not any(k[0] == sid for k in portal._CACHE)
    assert keep in db["patients"] and ksid in db["scans"] and (portal.SCANS / ksid).exists()   # others untouched
    assert other in db["patients"]
    last = json.loads(app.REVIEWS.read_text().strip().splitlines()[-1])
    assert last["event"] == "patient_deleted" and last["patient_id"] == pid and "Delete me" not in json.dumps(last)
    with pytest.raises(PermissionError):
        portal.delete_patient(USER, pid, pid)              # already gone


def test_p12_scan_tray_collects_three_or_more_slices(tmp_portal):
    pid = portal.add_patient(USER, "Tray patient", "45", "Male", "")
    p = PREDS.path.iloc[:4].tolist()
    files = save_slices(tmp_portal, p)
    tray = portal.tray_add([], files[:2])          # first upload: 2 slices
    tray = portal.tray_add(tray, [files[2]])       # second upload (or a camera photo): 1 more
    tray = portal.tray_add(tray, files[2:4])       # same file again is not doubled
    assert len(tray) == 4
    items, msg = portal.tray_view(tray)
    assert len(items) == 4 and "4 slice(s) ready" in msg
    sid, rejected = portal.create_scan(USER, pid, tray, "Axial", "2026-12-23", "09:30")
    scan = portal.load_db()["scans"][sid]
    assert len(scan["slices"]) == 4 and not rejected
    assert sorted(f.name for f in (portal.SCANS / sid).iterdir()) == ["001.png", "002.png", "003.png", "004.png"]
    assert portal.tray_view([])[0] == []
