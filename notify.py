"""Delivery of verification codes by email (SMTP) or SMS (Twilio REST API).

Configure with environment variables before starting the portal:
  Email: SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, SMTP_FROM (optional)
         e.g. Gmail: SMTP_HOST=smtp.gmail.com, SMTP_USER=you@gmail.com, SMTP_PASSWORD=<16-char app password>
  SMS:   TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM (a Twilio phone number, +E.164)

If a channel is not configured the portal runs in DEMO delivery mode: the message is printed in the
server terminal and appended to artifacts/portal/outbox.log instead of being sent. Never use demo
mode for real accounts.
"""
import base64
import datetime as dt
import os
import smtplib
import ssl
import urllib.parse
import urllib.request
from email.message import EmailMessage

from model import ART

OUTBOX = ART / "portal" / "outbox.log"


def email_configured():
    return all(os.environ.get(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"))


def sms_configured():
    return all(os.environ.get(k) for k in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM"))


def _demo(channel, to, text):
    OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now().isoformat(timespec='seconds')}  {channel.upper()} to {to}: {text}"
    with OUTBOX.open("a") as f:
        f.write(line + "\n")
    print(f"[portal] DEMO DELIVERY (not sent) {line}", flush=True)
    return "demo"


def send_email(to, subject, body):
    if not email_configured():
        return _demo("email", to, body)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.environ.get("SMTP_FROM") or os.environ["SMTP_USER"]
    msg["To"] = to
    msg.set_content(body)
    with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587")), timeout=20) as s:
        s.starttls(context=ssl.create_default_context())
        s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        s.send_message(msg)
    return "sent"


def send_sms(to, body):
    if not sms_configured():
        return _demo("sms", to, body)
    sid, token = os.environ["TWILIO_SID"], os.environ["TWILIO_TOKEN"]
    data = urllib.parse.urlencode({"To": to, "From": os.environ["TWILIO_FROM"], "Body": body}).encode()
    req = urllib.request.Request(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json", data=data)
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{sid}:{token}".encode()).decode())
    urllib.request.urlopen(req, timeout=20).read()
    return "sent"
