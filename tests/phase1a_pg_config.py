"""Explicit test-only PostgreSQL endpoint policy; no network or production fallback."""
import re
from dotenv import dotenv_values
from sqlalchemy.engine import make_url

TEST_DATABASE = "phase1a_test"
TEST_URL = "PHASE1A_TEST_DATABASE_URL"
REMOTE_APPROVAL = "PHASE1A_REMOTE_POSTGRES_APPROVED"
LOOPBACK = frozenset(("127.0.0.1", "::1"))
REMOTE_HOST = "remote-asiatech.runflare.com"


def read_test_url(root, inherited):
    """Use only the dedicated test variable; never load the application's env."""
    if TEST_URL in inherited:
        return inherited[TEST_URL]
    return dotenv_values(root / ".env", interpolate=False).get(TEST_URL)


def validate_test_url(value, *, allow_remote=False):
    """Allow explicit loopback or the separately opted-in AsiaTech host."""
    try:
        url = make_url(value)
        permitted = url.host in LOOPBACK or (allow_remote and url.host == REMOTE_HOST)
        if (url.drivername not in ("postgresql", "postgresql+psycopg2")
                or not permitted or type(url.port) is not int or not 1 <= url.port <= 65535
                or url.database != TEST_DATABASE or not url.username or not url.password
                or set(url.query) - {"sslmode"}
                or ("sslmode" in url.query and url.query["sslmode"] not in ("require", "verify-full"))):
            raise ValueError
        return url
    except Exception:
        # Never include the DSN or underlying parser error in diagnostics.
        raise ValueError("Use phase1a_test, explicit port and dedicated user/password; "
                         "remote AsiaTech requires --allow-remote-postgres; "
                         "only sslmode=require/verify-full options are allowed") from None


def expected_connect_kwargs(url):
    expected = {"dbname": url.database, "user": url.username, "password": url.password,
                "host": url.host, "port": url.port}
    if "sslmode" in url.query:
        expected["sslmode"] = url.query["sslmode"]
    return expected


def native_connection_allowed(expected, args, kwargs):
    options = kwargs.get("options", "")
    safe_options = not options or (isinstance(options, str) and
                                   re.fullmatch(r"-csearch_path=phase1a_[0-9a-f]{32}", options))
    return bool(expected is not None and not args and safe_options
                and not (set(kwargs) - (set(expected) | {"options"}))
                and all(kwargs.get(k) == v for k, v in expected.items()))


def backend_matches(url, row):
    """The proxy's external host/port need not match PostgreSQL's internal socket."""
    if row["db"] != url.database or row["usr"] != url.username:
        return False
    if url.host in LOOPBACK:
        return row["server"] == url.host and row["port"] == url.port
    # The native connection guard has already pinned the exact approved DSN.
    # This is not a DNS-to-backend identity check through the remote proxy.
    return (url.host == REMOTE_HOST and bool(row["server"])
            and type(row["port"]) is int and 1 <= row["port"] <= 65535)
