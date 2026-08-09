"""Resumable parallel HTTP range downloader with final MD5 verification.

This utility is intentionally dependency-free so it can run in the project's
base Python environment. Each worker owns a disjoint byte range, allowing an
interrupted download to resume without corrupting the final archive.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


CONTENT_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
PRINT_LOCK = threading.Lock()


@dataclass(frozen=True)
class Part:
    index: int
    start: int
    end: int
    path: Path

    @property
    def size(self) -> int:
        return self.end - self.start + 1


def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def build_parts(output: Path, total_size: int, workers: int) -> list[Part]:
    part_dir = output.with_name(output.name + ".parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    chunk = (total_size + workers - 1) // workers
    parts: list[Part] = []
    for index in range(workers):
        start = index * chunk
        if start >= total_size:
            break
        end = min(total_size - 1, start + chunk - 1)
        parts.append(Part(index, start, end, part_dir / f"part-{index:03d}.bin"))
    return parts


def download_part(
    url: str,
    part: Part,
    timeout: float,
    max_attempts: int,
    user_agent: str,
) -> tuple[int, int]:
    if part.path.exists() and part.path.stat().st_size > part.size:
        raise RuntimeError(f"{part.path} exceeds its expected size")

    failures = 0
    while True:
        current_size = part.path.stat().st_size if part.path.exists() else 0
        if current_size == part.size:
            log(f"part {part.index:03d}: complete ({part.size:,} bytes)")
            return part.index, part.size

        request_start = part.start + current_size
        request = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={request_start}-{part.end}",
                "User-Agent": user_agent,
                "Accept-Encoding": "identity",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"part {part.index:03d}: expected HTTP 206, got {response.status}"
                    )
                content_range = response.headers.get("Content-Range", "")
                match = CONTENT_RANGE_RE.fullmatch(content_range.strip())
                if not match or int(match.group(1)) != request_start:
                    raise RuntimeError(
                        f"part {part.index:03d}: invalid Content-Range {content_range!r}"
                    )

                part.path.parent.mkdir(parents=True, exist_ok=True)
                with part.path.open("ab") as handle:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        remaining = part.size - handle.tell()
                        if len(block) > remaining:
                            block = block[:remaining]
                        handle.write(block)
                        if handle.tell() == part.size:
                            break

            new_size = part.path.stat().st_size
            if new_size == part.size:
                log(f"part {part.index:03d}: complete ({part.size:,} bytes)")
                return part.index, part.size
            raise IOError(
                f"part {part.index:03d}: response ended at {new_size:,}/{part.size:,}"
            )
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            failures += 1
            if failures >= max_attempts:
                raise RuntimeError(
                    f"part {part.index:03d}: failed after {failures} attempts"
                ) from exc
            delay = min(60.0, 2.0 ** min(failures, 5)) + random.random()
            log(
                f"part {part.index:03d}: retry {failures}/{max_attempts} "
                f"after {delay:.1f}s ({exc})"
            )
            time.sleep(delay)


def assemble(parts: list[Part], output: Path, expected_md5: str | None) -> str:
    temporary = output.with_name(output.name + ".assembling")
    digest = hashlib.md5()
    with temporary.open("wb") as destination:
        for part in sorted(parts, key=lambda item: item.index):
            with part.path.open("rb") as source:
                while True:
                    block = source.read(8 * 1024 * 1024)
                    if not block:
                        break
                    destination.write(block)
                    digest.update(block)
    actual_md5 = digest.hexdigest()
    if expected_md5 and actual_md5.lower() != expected_md5.lower():
        raise RuntimeError(
            f"MD5 mismatch for {output.name}: expected {expected_md5}, got {actual_md5}"
        )
    os.replace(temporary, output)
    return actual_md5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--md5")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--connections", type=int)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument(
        "--user-agent",
        default="cancer-ml-research/1.0 (parallel range downloader)",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    parts = build_parts(args.output, args.size, max(1, args.workers))
    connections = args.connections or len(parts)
    connections = max(1, min(connections, len(parts)))
    log(
        f"downloading {args.size:,} bytes to {args.output} "
        f"with {len(parts)} parts and {connections} connections"
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=connections) as pool:
        futures = [
            pool.submit(
                download_part,
                args.url,
                part,
                args.timeout,
                args.max_attempts,
                args.user_agent,
            )
            for part in parts
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    actual_md5 = assemble(parts, args.output, args.md5)
    log(f"complete: {args.output} md5={actual_md5}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
