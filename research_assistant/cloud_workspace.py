"""Private, account-scoped workspace backups in Supabase Storage."""

from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
import re

from .workspace import MAX_WORKSPACE_BYTES


class SupabaseWorkspaceStore:
    """Store one private workspace archive beneath a server-derived user key.

    The secret key bypasses Storage RLS, so this class must only be used by the
    trusted Streamlit server. Callers must derive ``owner_key`` from the
    authenticated OIDC issuer and subject; never accept it from a widget.
    """

    def __init__(self, project_url: str, secret_key: str, bucket: str, owner_key: str):
        parsed_url = urlsplit(project_url.strip())
        if (
            parsed_url.scheme != "https"
            or not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("Supabase project URL must be a valid HTTPS URL.")
        if not secret_key.strip():
            raise ValueError("Supabase secret key is missing.")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", bucket):
            raise ValueError("Supabase bucket name may contain letters, numbers, dots, underscores, and hyphens.")
        if not re.fullmatch(r"[a-f0-9]{64}", owner_key):
            raise ValueError("Workspace owner key must be a SHA-256 hash of an authenticated identity.")
        self._base_url = f"{project_url.strip().rstrip('/')}/storage/v1/object"
        self._bucket = quote(bucket, safe="")
        self._path = f"papertrail/{owner_key}/workspace.zip"
        self._secret_key = secret_key.strip()

    def _request(self, method: str, body: bytes | None = None) -> bytes | None:
        object_path = quote(self._path, safe="/")
        request = Request(
            f"{self._base_url}/{self._bucket}/{object_path}",
            data=body,
            method=method,
            headers={
                "apikey": self._secret_key,
                "Content-Type": "application/zip",
                "Cache-Control": "no-store",
                **(
                    {"Authorization": f"Bearer {self._secret_key}"}
                    if self._secret_key.startswith("eyJ")
                    else {}
                ),
                **({"x-upsert": "true"} if method == "POST" else {}),
            },
        )
        try:
            with urlopen(request, timeout=120) as response:
                response_body = response.read(MAX_WORKSPACE_BYTES + 1)
        except HTTPError as error:
            message = error.read(2_000).decode("utf-8", errors="replace")
            if method == "GET" and error.code == 404 and "object not found" in message.casefold():
                return None
            raise ValueError(
                f"Private workspace storage returned HTTP {error.code}. "
                "Check the bucket, project URL, secret key, and storage limits."
            ) from error
        except (URLError, TimeoutError, OSError) as error:
            raise ValueError("Could not reach private workspace storage. Check the connection and try again.") from error

        if len(response_body) > MAX_WORKSPACE_BYTES:
            raise ValueError("Private workspace backup exceeds Papertrail's 100 MB limit.")
        if method == "GET":
            return response_body
        return b""

    def load(self) -> bytes | None:
        """Download this authenticated user's workspace, if one is saved."""
        return self._request("GET")

    def save(self, archive: bytes) -> None:
        """Replace this authenticated user's private workspace backup."""
        if not isinstance(archive, bytes) or not archive:
            raise ValueError("Workspace archive is empty or invalid.")
        if len(archive) > MAX_WORKSPACE_BYTES:
            raise ValueError("Workspace backup exceeds Papertrail's 100 MB limit.")
        self._request("POST", archive)
