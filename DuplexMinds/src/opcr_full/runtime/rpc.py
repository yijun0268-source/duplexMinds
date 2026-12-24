"""Small, inspectable shared-filesystem RPC; requests have unique identities."""

import os
import time
import uuid

from opcr_full.errors import InfrastructureError, UnresolvedVerdict
from opcr_full.paths import dump, path, read


class QueueClient:
    def __init__(self, directory, timeout=3600):
        self.directory = path(directory, write=True)
        self.timeout = timeout

    def request(self, body):
        identity = f"{time.time_ns():020d}_{uuid.uuid4().hex}"
        request = self.directory / "requests" / identity / "request.json"
        dump(request, {"id": identity, "created": time.time(), "body": body})
        marker = self.directory / "pending" / f"{identity}.json"
        dump(marker, {"id": identity})
        response = request.parent / "response.json"
        deadline = time.monotonic() + self.timeout
        while not response.exists():
            ancestors = [p for p in self.directory.parents if p.parent.name == "services"]
            if ancestors and (ancestors[0] / "failed.json").exists():
                raise InfrastructureError("Cluster launch failed; discard unfinished trajectories")
            if (self.directory / "failed.json").exists():
                raise InfrastructureError(f"Worker failed: {self.directory}")
            if time.monotonic() > deadline:
                raise InfrastructureError(f"Worker timed out: {self.directory}")
            time.sleep(0.05)
        result = read(response)
        if result.get("id") == identity and result.get("error_kind") == "unresolved_judgment":
            raise UnresolvedVerdict(result["error"], str(request))
        if result.get("id") != identity or not result.get("passed"):
            raise InfrastructureError(str(result.get("error", "Invalid worker response")))
        return result["result"]


def pending(directory):
    directory = path(directory)
    # Scan only outstanding work. A full epoch may leave hundreds of thousands
    # of audit receipts, which must not be re-scanned for every small batch.
    return [
        directory / "requests" / marker.stem / "request.json"
        for marker in sorted((directory / "pending").glob("*.json"))
    ]


def claim(request, worker):
    """Atomic mkdir ensures only one of the two judge replicas owns a request."""
    try:
        (request.parent / "claim").mkdir()
    except FileExistsError:
        return False
    dump(
        request.parent / "claim/owner.json",
        {"worker": worker, "pid": os.getpid(), "time": time.time()},
    )
    return True


def respond(request, result=None, error=None, error_kind=None):
    identity = read(request)["id"]
    dump(
        request.parent / "response.json",
        {
            "id": identity,
            "passed": error is None,
            "result": result,
            "error": error,
            "error_kind": error_kind,
        },
    )
    (request.parents[2] / "pending" / f"{identity}.json").unlink(missing_ok=True)
