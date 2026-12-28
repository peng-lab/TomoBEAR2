"""Fetch reference density maps from EMDB by accession code.

Maps are distributed as gzipped CCP4 files at a predictable path, so no
directory listing or per-entry layout description is needed (unlike EMPIAR,
see `empiar.py`). Downloads are cached: an entry already present locally is
reused rather than re-fetched.

The map comes from the same EBI file server as EMPIAR's data, which refuses
connections for minutes at a time (max, 28 December 2026: "Connection refused"
for EMD-54612, the RyR1 lanes' template). It is fetched the way the series are,
by `empiar.download_file` under `empiar.call_with_retries`: a refusal, a 403 or
5xx, a connection gone quiet or a transfer cut short is tried again after 30,
60, 120, 240 and 480 s, resuming from the `.part` the last attempt left.
"""

from __future__ import annotations

import gzip
import re
import shutil
import time
import zlib
from collections.abc import Callable
from pathlib import Path

from tomobear.empiar import (
    DEFAULT_RETRIES,
    DEFAULT_RETRY_WAIT_S,
    DEFAULT_TIMEOUT_S,
    IncompleteDownloadError,
    call_with_retries,
    download_file,
)

EMDB_MAP_URL_TEMPLATE = (
    "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{number}/map/emd_{number}.map.gz"
)

_ACCESSION_PATTERN = re.compile(r"^(?:emd[-_]?)?(\d{4,5})$", re.IGNORECASE)


def normalize_emdb_id(emdb_id: str) -> str:
    """Return the bare numeric part of an EMDB accession.

    Accepts `2638`, `EMD-2638`, `emd_2638`, and similar spellings.
    """

    match = _ACCESSION_PATTERN.match(emdb_id.strip())
    if match is None:
        raise ValueError(
            f"unrecognized EMDB accession {emdb_id!r}; expected forms like '2638' or 'EMD-2638'"
        )
    return match.group(1)


def emdb_map_url(emdb_id: str) -> str:
    """Return the direct download URL for one EMDB entry's primary map."""

    return EMDB_MAP_URL_TEMPLATE.format(number=normalize_emdb_id(emdb_id))


def fetch_emdb_map(
    emdb_id: str,
    *,
    cache_dir: Path,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
    chunk_size: int = 8 * 1024 * 1024,
    retries: int = DEFAULT_RETRIES,
    retry_wait_s: float = DEFAULT_RETRY_WAIT_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download and decompress one EMDB map, reusing a cached copy when present.

    Returns the path of the decompressed `.map` file. A failure that waiting may
    mend is retried (module docstring); one that outlasts `retries` raises
    `empiar.DownloadGaveUp`, and a 404 is raised at once.
    """

    number = normalize_emdb_id(emdb_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / f"emd_{number}.map"
    if destination.is_file() and not overwrite:
        _emit(progress, f"using cached EMDB map {destination}")
        return destination

    url = emdb_map_url(number)
    archive = cache_dir / f"emd_{number}.map.gz"
    _emit(progress, f"downloading {url}")

    def attempt(attempt: int) -> None:
        # `overwrite` is for the first attempt only: a retry resumes what the
        # failed one left in the .part.
        download_file(
            url,
            archive,
            overwrite=overwrite and attempt == 0,
            chunk_size=chunk_size,
            progress=progress,
            timeout_s=timeout_s,
        )
        _emit(progress, f"decompressing {archive.name}")
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with gzip.open(archive, "rb") as source, temporary.open("wb") as handle:
                shutil.copyfileobj(source, handle)
        except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
            # A gzip cut short that the server announced no size for: not a
            # file to keep, and asked for again from the start.
            archive.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)
            raise IncompleteDownloadError(f"{url}: the archive did not decompress ({exc})") from exc
        temporary.replace(destination)
        archive.unlink()

    call_with_retries(
        attempt,
        what=url,
        retries=retries,
        retry_wait_s=retry_wait_s,
        progress=progress,
        sleep=sleep,
    )
    return destination


def _emit(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)
