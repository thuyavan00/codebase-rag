"""Request helpers with no web-framework dependency (so base-deps tests cover them)."""

from __future__ import annotations


def client_ip(forwarded_for: str, socket_host: str, trusted_hops: int) -> str:
    """The client IP to rate-limit on.

    Never the left end of X-Forwarded-For: the client controls it, so trusting it
    lets anyone dodge the limit with a made-up header. Take the entry the
    outermost trusted proxy appended instead.
    """
    if trusted_hops <= 0:
        return socket_host
    entries = [e.strip() for e in forwarded_for.split(",") if e.strip()]
    if len(entries) < trusted_hops:
        return socket_host
    return entries[-trusted_hops]
