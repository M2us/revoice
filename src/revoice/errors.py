"""Errors the user sees: one exception type with a readable Russian message, never a traceback."""


class RevoiceError(Exception):
    """A user-facing error with a readable message."""
