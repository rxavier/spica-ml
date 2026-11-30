#!/usr/bin/env python3
"""Spotify user OAuth helper for playlist item reads.

  python scripts/spotify_auth.py --url
  python scripts/spotify_auth.py --code <code>

The redirect URI must exactly match the Spotify app setting.
"""
import argparse
import json
import os
import secrets
import time
import urllib.parse
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / ".env"
TOKEN = ROOT / ".spotify-token.json"
SCOPES = "playlist-read-private playlist-read-collaborative"


def load_env():
    if not ENV.exists():
        raise SystemExit(f"missing {ENV}")
    for line in ENV.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def redirect_uri() -> str:
    load_env()
    return os.environ.get("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8080/callback")


def auth_url() -> str:
    load_env()
    cid = os.environ.get("SPOTIFY_CLIENT_ID", "")
    if not cid:
        raise SystemExit("SPOTIFY_CLIENT_ID missing in .env")
    q = urllib.parse.urlencode({
        "client_id": cid,
        "response_type": "code",
        "redirect_uri": redirect_uri(),
        "scope": SCOPES,
        "state": secrets.token_urlsafe(16),
        "show_dialog": "true",
    })
    return "https://accounts.spotify.com/authorize?" + q


def exchange(code: str):
    load_env()
    cid = os.environ.get("SPOTIFY_CLIENT_ID", "")
    sec = os.environ.get("SPOTIFY_CLIENT_SECRET", "")
    if not cid or not sec:
        raise SystemExit("client credentials missing in .env")
    r = httpx.post(
        "https://accounts.spotify.com/api/token",
        data={"grant_type": "authorization_code", "code": code,
              "redirect_uri": redirect_uri()},
        auth=(cid, sec),
        timeout=20,
    )
    if not r.is_success:
        raise SystemExit(f"token exchange failed: {r.status_code} {r.text}")
    data = r.json()
    data["expires_at"] = int(time.time()) + int(data.get("expires_in", 3600))
    TOKEN.write_text(json.dumps(data, indent=2))
    TOKEN.chmod(0o600)
    print("wrote", TOKEN)
    print("scopes", data.get("scope"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", action="store_true")
    p.add_argument("--code")
    args = p.parse_args()
    if args.code:
        code = args.code
        if "code=" in code:
            parsed = urllib.parse.urlparse(code)
            vals = urllib.parse.parse_qs(parsed.query or code)
            code = (vals.get("code") or [""])[0]
        exchange(code)
    else:
        print(auth_url())


if __name__ == "__main__":
    main()
