from codebase_rag.netutil import client_ip


def test_no_trusted_proxy_uses_socket_address():
    assert client_ip("1.2.3.4", "10.0.0.1", 0) == "10.0.0.1"


def test_takes_entry_appended_by_trusted_proxy():
    assert client_ip("198.51.100.5", "10.0.0.1", 1) == "198.51.100.5"


def test_spoofed_left_entries_are_ignored():
    # A client sends its own X-Forwarded-For; Cloud Run appends the real IP.
    real = "198.51.100.5"
    assert client_ip(f"203.0.113.7, {real}", "10.0.0.1", 1) == real
    assert client_ip(f"203.0.113.99, 1.1.1.1, {real}", "10.0.0.1", 1) == real


def test_two_trusted_hops():
    assert client_ip("spoof, 198.51.100.5, 35.191.0.1", "10.0.0.1", 2) == "198.51.100.5"


def test_header_shorter_than_hops_falls_back_to_socket():
    assert client_ip("", "10.0.0.1", 1) == "10.0.0.1"
