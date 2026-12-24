"""The same request interface for immediate tool results and asynchronous grading."""

from opcr_full.paths import relative
from opcr_full.runtime.rpc import QueueClient


class JudgeClient:
    def __init__(self, directory, timeout=900):
        self.rpc = QueueClient(directory, timeout)

    def request(self, kind, payload):
        result = self.rpc.request({"kind": kind, "payload": payload})
        return result
