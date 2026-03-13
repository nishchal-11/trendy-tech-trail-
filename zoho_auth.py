"""
zoho_auth.py — Full OAuth2 flow for Zoho Desk API.

Usage:
  python zoho_auth.py   (run ONCE to get initial tokens)

After that, other scripts call get_valid_access_token() to auto-refresh.
"""

import os
import webbrowser
import requests
import re
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv

load_dotenv()

ZOHO_CLIENT_ID = os.getenv("ZOHO_CLIENT_ID")
ZOHO_CLIENT_SECRET = os.getenv("ZOHO_CLIENT_SECRET")
ZOHO_REDIRECT_URI = os.getenv("ZOHO_REDIRECT_URI")
ZOHO_ORG_ID = os.getenv("ZOHO_ORG_ID")

# Token endpoint (India datacenter)
TOKEN_URL = "https://accounts.zoho.in/oauth/v2/token"

# ─── .env file path (same directory as this script) ───
ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


# ───────────────────────────────────────────────────────────────
# Helper: update a key in the .env file
# ───────────────────────────────────────────────────────────────
def _update_env_file(key: str, value: str):
    """Write or overwrite a key=value line in the .env file."""
    try:
        with open(ENV_FILE, "r") as f:
            lines = f.readlines()

        found = False
        new_lines = []
        for line in lines:
            if line.strip().startswith(f"{key}="):
                new_lines.append(f"{key}={value}\n")
                found = True
            else:
                new_lines.append(line)

        if not found:
            new_lines.append(f"{key}={value}\n")

        with open(ENV_FILE, "w") as f:
            f.writelines(new_lines)
    except Exception as e:
        print(f"[AUTH ERROR] Could not update .env file: {e}")


# ───────────────────────────────────────────────────────────────
# STEP 1-2: OAuth redirect handler — tiny HTTP server
# ───────────────────────────────────────────────────────────────
class OAuthCallbackHandler(BaseHTTPRequestHandler):
    """Handles the Zoho OAuth redirect and captures the authorization code."""

    authorization_code = None

    def do_GET(self):
        """Capture the 'code' param from the redirect URL."""
        try:
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)

            if "code" in params:
                OAuthCallbackHandler.authorization_code = params["code"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<html><body><h2>Authorization successful!</h2>"
                    b"<p>You can close this tab and return to the terminal.</p>"
                    b"</body></html>"
                )
                print(f"[AUTH] Authorization code captured successfully.")
            else:
                self.send_response(400)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<html><body><h2>Error: No code received.</h2></body></html>")
                print("[AUTH ERROR] No authorization code in redirect URL.")
        except Exception as e:
            print(f"[AUTH ERROR] Callback handler error: {e}")

    def log_message(self, format, *args):
        """Suppress default HTTP server logging."""
        pass


# ───────────────────────────────────────────────────────────────
# STEP 3-5: Exchange code for tokens and save to .env
# ───────────────────────────────────────────────────────────────
def exchange_code_for_tokens(code: str):
    """Exchange authorization code for access_token and refresh_token."""
    try:
        payload = {
            "grant_type": "authorization_code",
            "client_id": ZOHO_CLIENT_ID,
            "client_secret": ZOHO_CLIENT_SECRET,
            "redirect_uri": ZOHO_REDIRECT_URI,
            "code": code,
        }

        response = requests.post(TOKEN_URL, data=payload, timeout=30)
        data = response.json()

        if "access_token" not in data:
            print(f"[AUTH ERROR] Token exchange failed: {data}")
            return False

        access_token = data["access_token"]
        refresh_token = data.get("refresh_token", "")

        # Write tokens back into the .env file
        _update_env_file("ZOHO_ACCESS_TOKEN", access_token)
        if refresh_token:
            _update_env_file("ZOHO_REFRESH_TOKEN", refresh_token)

        print("[AUTH] Authentication successful. Tokens saved to .env")
        return True

    except Exception as e:
        print(f"[AUTH ERROR] Token exchange failed: {e}")
        return False


# ───────────────────────────────────────────────────────────────
# Token cache — avoid hammering Zoho refresh endpoint
# ───────────────────────────────────────────────────────────────
import time as _time

_cached_token = None
_token_timestamp = 0
TOKEN_TTL = 2700  # 45 minutes (Zoho tokens last ~1 hour, refresh early)


# ───────────────────────────────────────────────────────────────
# get_valid_access_token() — called by other modules
# ───────────────────────────────────────────────────────────────
def get_valid_access_token() -> str:
    """
    Return a valid access token. Uses an in-memory cache so we only
    refresh once every 45 minutes instead of on every API call.
    """
    global _cached_token, _token_timestamp

    # Return cached token if still fresh
    if _cached_token and (_time.time() - _token_timestamp) < TOKEN_TTL:
        return _cached_token

    try:
        # Re-read .env to get latest refresh token
        load_dotenv(override=True)
        refresh_token = os.getenv("ZOHO_REFRESH_TOKEN")

        if not refresh_token:
            print("[AUTH ERROR] No refresh token found. Run 'python zoho_auth.py' first.")
            return ""

        payload = {
            "grant_type": "refresh_token",
            "client_id": os.getenv("ZOHO_CLIENT_ID"),
            "client_secret": os.getenv("ZOHO_CLIENT_SECRET"),
            "refresh_token": refresh_token,
        }

        response = requests.post(TOKEN_URL, data=payload, timeout=30)
        data = response.json()

        if "access_token" not in data:
            print(f"[AUTH ERROR] Token refresh failed: {data}")
            # If we have a cached token, return it as fallback
            if _cached_token:
                print("[AUTH] Using previously cached token as fallback.")
                return _cached_token
            return ""

        access_token = data["access_token"]

        # Cache the token in memory
        _cached_token = access_token
        _token_timestamp = _time.time()
        print(f"[AUTH] Token refreshed and cached (valid for {TOKEN_TTL//60} min).")

        # Update .env with new access token
        _update_env_file("ZOHO_ACCESS_TOKEN", access_token)

        return access_token

    except Exception as e:
        print(f"[AUTH ERROR] Token refresh failed: {e}")
        return ""


# ───────────────────────────────────────────────────────────────
# Main: run the full OAuth flow (STEP 1 → STEP 6)
# ───────────────────────────────────────────────────────────────
def main():
    """Run the full Zoho OAuth2 authorization flow."""

    # Parse port from redirect URI
    parsed_uri = urlparse(ZOHO_REDIRECT_URI)
    port = parsed_uri.port or 5000

    # STEP 1: Build authorization URL and open in browser
    scope = "Desk.tickets.READ,Desk.tickets.UPDATE,Desk.contacts.READ,Desk.basic.READ,Desk.settings.READ"
    auth_url = (
        f"https://accounts.zoho.in/oauth/v2/auth"
        f"?scope={scope}"
        f"&client_id={ZOHO_CLIENT_ID}"
        f"&response_type=code"
        f"&access_type=offline"
        f"&redirect_uri={ZOHO_REDIRECT_URI}"
        f"&prompt=consent"
    )

    print(f"[AUTH] Opening browser for Zoho authorization...")
    print(f"[AUTH] If browser doesn't open, visit this URL manually:\n{auth_url}\n")
    webbrowser.open(auth_url)

    # STEP 2: Start local HTTP server to capture the redirect
    print(f"[AUTH] Waiting for OAuth redirect on port {port}...")
    server = HTTPServer(("127.0.0.1", port), OAuthCallbackHandler)

    # Handle just one request (the redirect)
    server.handle_request()

    code = OAuthCallbackHandler.authorization_code
    if not code:
        print("[AUTH ERROR] No authorization code received. Aborting.")
        return

    # STEP 3-5: Exchange code for tokens and save
    exchange_code_for_tokens(code)


if __name__ == "__main__":
    main()
