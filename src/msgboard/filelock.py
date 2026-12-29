"""Exclusive non-blocking lock on one data directory.

`msgboard` runs one server per database; the lock on `server.lock` is what keeps a
second process from opening the same board. POSIX takes an advisory `flock`;
Windows takes an `msvcrt` byte-range lock on the file's first byte. Both raise
`LockUnavailable` when somebody else already holds it.
"""

import os
from pathlib import Path


class LockUnavailable(Exception):
    """another process already holds this data directory's lock"""


if os.name == "nt":
    import msvcrt

    def _take(fh) -> None:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"\0")
            fh.flush()
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise LockUnavailable() from None

    def _drop(fh) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _take(fh) -> None:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LockUnavailable() from None

    def _drop(fh) -> None:
        fcntl.flock(fh, fcntl.LOCK_UN)


def acquire(path: Path):
    """Open `path` and take the exclusive lock; return the open handle that holds it."""
    fh = open(path, "a+b")
    try:
        _take(fh)
    except BaseException:
        fh.close()
        raise
    return fh


def release(fh) -> None:
    """Drop the lock and close the handle it was taken on."""
    try:
        _drop(fh)
    finally:
        fh.close()
