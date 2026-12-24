"""Failures which must never be converted into incorrect-answer rewards."""


class InfrastructureError(RuntimeError):
    """Sampling, judging or tool infrastructure could not produce valid evidence."""


class UnresolvedVerdict(InfrastructureError):
    """A particular judgment is unusable; exclude its whole question group."""

    def __init__(self, message, evidence=None):
        super().__init__(message)
        self.evidence = evidence
