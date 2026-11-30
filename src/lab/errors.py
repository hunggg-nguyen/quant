"""Typed errors shared across the engine."""


class LabError(Exception):
    code = "LAB_ERROR"


class InsufficientHistory(LabError):
    code = "INSUFFICIENT_HISTORY"


class NavNonPositive(LabError):
    code = "NAV_NONPOSITIVE"


class InvalidSpec(LabError):
    code = "INVALID_SPEC"
