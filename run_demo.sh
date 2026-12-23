#!/usr/bin/env bash
# Start the local LLM server (if needed) and the doctor portal at http://127.0.0.1:7860
# HOST=0.0.0.0 to share on the Wi-Fi. UI=classic to run the original single-page app (app.py).
cd "$(dirname "$0")"
# Email/SMS settings for verification codes (see mail.env.example). Kept out of the code.
if [ -f mail.env ]; then set -a; . ./mail.env; set +a; echo "Loaded email settings from mail.env"; fi
if ! curl -s http://127.0.0.1:11434/api/tags > /dev/null; then
  echo "Starting ollama..."
  nohup ollama serve > /tmp/ollama.log 2>&1 &
  sleep 4
fi
ollama list | grep -q "qwen2.5:3b-instruct" || ollama pull qwen2.5:3b-instruct
# Shared on the Wi-Fi: turn HTTPS on by default, because browsers block the webcam on plain http
# (except on this computer). HTTPS=0 keeps plain http.
if [ "$HOST" = "0.0.0.0" ] && [ -z "$HTTPS" ]; then HTTPS=1; fi
# HTTPS=1: self-signed certificate so phones/laptops on the Wi-Fi may use the camera (browsers allow it only on https).
if [ "$HTTPS" = "1" ]; then
  mkdir -p artifacts/portal/certs
  if [ ! -f artifacts/portal/certs/key.pem ]; then
    openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=neuroassist.local" \
      -keyout artifacts/portal/certs/key.pem -out artifacts/portal/certs/cert.pem 2>/dev/null
    chmod 600 artifacts/portal/certs/key.pem
  fi
  export SSL_CERT=artifacts/portal/certs/cert.pem SSL_KEY=artifacts/portal/certs/key.pem
  IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  echo "HTTPS on: open https://${IP:-<this computer IP>}:7860 and accept the certificate warning once (Advanced -> Proceed)."
fi
if [ "$UI" = "classic" ]; then python3 -W ignore app.py; exit; fi
if [ "$HTTPS" = "1" ] && [ "$HOST" = "0.0.0.0" ]; then
  # One port for every link: the forwarder takes http:// and https:// on 7860 (http is redirected to https)
  # and passes https through to the portal, which listens only on this computer at 7861.
  python3 -u https_redirect.py &
  FWD=$!
  trap 'kill $FWD 2>/dev/null' EXIT
  echo "Plain http://${IP}:7860 links are redirected to https automatically."
  HOST=127.0.0.1 PORT=7861 python3 -W ignore portal.py
else
  python3 -W ignore portal.py
fi
