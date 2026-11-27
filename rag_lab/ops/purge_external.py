"""Empty the shared cache this install is configured to use. Part of `make factory-reset`.

Under CACHE_BACKEND=postgres the cached answers live on a server, so deleting the local folders does not touch them and
a "zero-trace" reset must. If it cannot be reached the line says NOT PURGED, loudly, and the command exits non-zero: it
never claims a wipe that did not happen.
"""
from __future__ import annotations

import sys

from rag_lab.config import settings


def purge() -> tuple[list[str], bool]:
    """(report lines, everything configured was purged)."""
    if settings.cache_backend != "postgres":
        return ["No external store is configured: nothing to purge beyond the local folders."], True
    from rag_lab.retrieval.semantic_cache import cache_backend_status, cache_stats, clear_cache

    healthy, where = cache_backend_status()
    if not healthy:
        return [f"NOT PURGED: {where}. The cached answers are still there."], False
    clear_cache()
    remaining = cache_stats()["total_entries"]
    if remaining:
        return [f"NOT PURGED: {remaining} cached answer(s) remain in the {where}."], False
    return [f"Emptied the {where}."], True


def main() -> int:
    lines, complete = purge()
    for line in lines:
        print(line)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
