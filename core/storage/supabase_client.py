"""
Supabase client (DB-WIN-1, 2026-12-04).

Why this file builds its own HTTP client:
supabase-py's sub-clients (postgrest, storage, auth, functions) each open
their own httpx client with http2=True. On Windows, HTTP/2 connections to
Supabase drop from time to time ("Server disconnected", SSL EOF, TLS
handshake timeouts, WinError 10054). db_retry.py retries the reads, but
writes that may have reached the database can't be retried safely.

Fix: one shared httpx client on HTTP/1.1, passed to every sub-client
through SyncClientOptions(httpx_client=...). The sub-clients send full URLs
and their own headers on each request, so one shared client works for all
of them.

Rollback without a code change: set SUPABASE_HTTP2=1 in the environment
before starting the server. The client then goes back to HTTP/2.
"""

import os

import httpx
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions

from core.config.settings import settings
from shared.logger import get_logger

logger = get_logger(__name__)

USE_HTTP2 = os.getenv("SUPABASE_HTTP2", "0").strip() == "1"

# 120 s matches postgrest's own default; connect stays short so a dead
# network fails fast and db_retry can try once more.
TIMEOUT = httpx.Timeout(120.0, connect=15.0)
# Close idle sockets before Supabase's side does, so a reused socket is
# rarely a dead one.
LIMITS = httpx.Limits(max_connections=20, max_keepalive_connections=10,
                      keepalive_expiry=20.0)

http_client = httpx.Client(
    http2=USE_HTTP2,
    timeout=TIMEOUT,
    limits=LIMITS,
    follow_redirects=True,
)

supabase = create_client(
    settings.SUPABASE_URL,
    settings.SUPABASE_SERVICE_KEY,
    options=SyncClientOptions(httpx_client=http_client),
)

logger.info("supabase client: %s (shared httpx client)",
            "HTTP/2" if USE_HTTP2 else "HTTP/1.1")