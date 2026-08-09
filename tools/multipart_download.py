"""Resumable multipart HTTP downloader with checksum verification.

The script is intentionally dependency-free so the public experiment data can
be downloaded on a clean Python installation. Each byte range is stored in a
separate ``.partNNN`` file, which makes interrupted downloads safe to resume.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import math
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


USER_AGENT = "cancer-ml-reproducible-experiment/1.0"
PRINT_LOCK = threading.Lock()


def _request(url: str, start: int | None = None, end: int | None = None):
    headers = {"User-Agent": USER_AGENT}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    return urllib.request.Request(url, headers=headers)


def probe_size(url: str) -> int:
    request = _request(url)
    request.method = "HEAD"
    with urllib.request.urlopen(request, timeout=60) as response:
        value = response.headers.get("Content-Length")
    if value is None:
        raise RuntimeError("Server did not provide Content-Length")
    return int(value)


def expected_range(total_size: int, workers: int, index: int) -> tuple[int, int]:
    part_size = math.ceil(total_size / workers)
    start = index * part_size
    end = min(total_size - 1, (index + 1) * part_size - 1)
    return start, end


def download_part(
    *,
    url: str,
    path: Path,
    start: int,
    end: int,
    retries: int,
) -> None:
    expected_size = end - start + 1
    current_size = path.stat().st_size if path.exists() else 0
    if current_size > expected_size:
        raise RuntimeError(
            f"{path.name} is larger than its expected byte range "
            f"({current_size} > {expected_size})"
        )
    if current_size == expected_size:
        return

    attempt = 0
    while current_size < expected_size:
        absolute_start = start + current_size
        try:
            request = _request(url, absolute_start, end)
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", None)
                content_range = response.headers.get("Content-Range", "")
                if status != 206 or not content_range.startswith(
                    f"bytes {absolute_start}-{end}/"
                ):
                    raise RuntimeError(
                        f"Unexpected range response: status={status}, "
                        f"Content-Range={content_range!r}"
                    )
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("ab") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            current_size = path.stat().st_size
            attempt = 0
        except (
            OSError,
            RuntimeError,
            urllib.error.HTTPError,
            urllib.error.URLError,
        ) as exc:
            attempt += 1
            if attempt > retries:
                raise RuntimeError(
                    f"{path.name} failed after {retries} retries: {exc}"
                ) from exc
            delay = min(60, 2**attempt)
            with PRINT_LOCK:
                print(
                    f"RETRY part={path.name} attempt={attempt} "
                    f"delay={delay}s error={exc}",
                    flush=True,
                )
            time.sleep(delay)
            current_size = path.stat().st_size if path.exists() else 0

    if current_size != expected_size:
        raise RuntimeError(
            f"{path.name} has {current_size} bytes, expected {expected_size}"
        )


def checksum(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assemble(parts: list[Path], destination: Path, expected_size: int) -> None:
    temporary = destination.with_suffix(destination.suffix + ".assembling")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    actual_size = temporary.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Assembled file has {actual_size} bytes, expected {expected_size}"
        )
    os.replace(temporary, destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--expected-size", type=int)
    parser.add_argument("--expected-md5")
    parser.add_argument("--retries", type=int, default=12)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    total_size = args.expected_size or probe_size(args.url)
    part_paths = [
        output.with_suffix(output.suffix + f".part{index:03d}")
        for index in range(args.workers)
    ]

    if output.exists() and output.stat().st_size == total_size:
        if args.expected_md5:
            actual_md5 = checksum(output)
            if actual_md5.lower() != args.expected_md5.lower():
                raise RuntimeError(
                    f"Existing file MD5 mismatch: {actual_md5} != "
                    f"{args.expected_md5}"
                )
        print(f"ALREADY_COMPLETE output={output}", flush=True)
        return 0

    # A prior single-stream curl download is a valid prefix of the first part.
    if output.exists() and not any(path.exists() for path in part_paths):
        first_start, first_end = expected_range(total_size, args.workers, 0)
        first_expected = first_end - first_start + 1
        existing_size = output.stat().st_size
        if existing_size <= first_expected:
            os.replace(output, part_paths[0])
            print(
                f"ADOPTED_PREFIX bytes={existing_size} part={part_paths[0].name}",
                flush=True,
            )
        else:
            raise RuntimeError(
                "Incomplete destination is larger than multipart range 0; "
                "move it aside before retrying"
            )

    stop_event = threading.Event()

    def report_progress() -> None:
        started = time.monotonic()
        previous_bytes = 0
        previous_time = started
        while not stop_event.wait(10):
            current_bytes = sum(
                min(
                    path.stat().st_size if path.exists() else 0,
                    expected_range(total_size, args.workers, index)[1]
                    - expected_range(total_size, args.workers, index)[0]
                    + 1,
                )
                for index, path in enumerate(part_paths)
            )
            now = time.monotonic()
            interval_rate = (current_bytes - previous_bytes) / max(
                now - previous_time, 1e-6
            )
            elapsed_rate = current_bytes / max(now - started, 1e-6)
            print(
                f"PROGRESS bytes={current_bytes}/{total_size} "
                f"percent={100 * current_bytes / total_size:.2f} "
                f"rate_mib_s={interval_rate / 2**20:.2f} "
                f"average_mib_s={elapsed_rate / 2**20:.2f}",
                flush=True,
            )
            previous_bytes = current_bytes
            previous_time = now

    reporter = threading.Thread(target=report_progress, daemon=True)
    reporter.start()

    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            futures = []
            for index, path in enumerate(part_paths):
                start, end = expected_range(total_size, args.workers, index)
                futures.append(
                    executor.submit(
                        download_part,
                        url=args.url,
                        path=path,
                        start=start,
                        end=end,
                        retries=args.retries,
                    )
                )
            for future in concurrent.futures.as_completed(futures):
                future.result()
    finally:
        stop_event.set()
        reporter.join(timeout=2)

    assemble(part_paths, output, total_size)
    actual_md5 = checksum(output)
    if args.expected_md5 and actual_md5.lower() != args.expected_md5.lower():
        raise RuntimeError(
            f"MD5 mismatch: {actual_md5} != {args.expected_md5.lower()}"
        )
    for part in part_paths:
        part.unlink()

    print(
        f"COMPLETE output={output} bytes={output.stat().st_size} "
        f"md5={actual_md5}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("INTERRUPTED", file=sys.stderr, flush=True)
        raise SystemExit(130)
