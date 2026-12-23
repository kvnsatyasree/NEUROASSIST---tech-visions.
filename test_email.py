"""Send one test email with the settings in mail.env.   Usage:  python3 test_email.py you@example.com"""
import os
import sys
from pathlib import Path

env = Path(__file__).with_name("mail.env")
if env.exists():
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))

import notify  # noqa: E402

if len(sys.argv) != 2:
    sys.exit("Usage: python3 test_email.py you@example.com")
if not notify.email_configured():
    sys.exit("Email is not configured: copy mail.env.example to mail.env and fill in SMTP_USER and SMTP_PASSWORD.")
try:
    notify.send_email(sys.argv[1], "Neuroassist: test email",
                      "This is a test. Email verification codes will be sent from this address.")
except Exception as e:
    sys.exit(f"FAILED: {type(e).__name__}: {e}\n"
             "Check: 2-Step Verification is on, you used an App Password (not your Gmail password), "
             "and SMTP_USER is the same Gmail address.")
print(f"Sent. Check the inbox (and spam folder) of {sys.argv[1]}.")
