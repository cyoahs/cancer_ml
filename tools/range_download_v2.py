"""Resumable parallel range downloader with strict part boundaries and MD5."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


CONTENT_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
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
    result: list[Part] = []
    for index in range(workers):
        start = index * chunk
        if start >= total_size:
            break
        end = min(total_size - 1, start + chunk - 1)
        result.append(
            Part(index, start, end, part_dir / f"part-{index:03d}.bin")
        )
    return result


def normalize_part(part: Part) -> None:
    """Discard only bytes beyond this part's assigned inclusive range."""
    if not part.path.exists():
        return
    current = part.path.stat().st_size
    if current > part.size:
        with part.path.open("r+b") as handle:
            handle.truncate(part.size)
        log(
            f"part {part.index:03d}: truncated invalid tail "
            f"{current:,}->{part.size:,}"
        )


def download_part(
    url: str,
    part: Part,
    *,
    total_size: int,
    timeout: float,
    max_attempts: int,
    user_agent: str,
) -> tuple[int, int]:
    normalize_part(part)
    failures = 0
    while True:
        current_size = part.path.stat().st_size if part.path.exists() else 0
        if current_size == part.size:
            log(f"part {part.index:03d}: complete ({part.size:,} bytes)")
            return part.index, part.size
        if current_size > part.size:
            raise RuntimeError(f"{part.path} exceeds its expected size")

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
                content_range = response.headers.get("Content-Range", "")
                match = CONTENT_RANGE_RE.fullmatch(content_range.strip())
                if (
                    response.status != 206
                    or not match
                    or int(match.group(1)) != request_start
                    or int(match.group(2)) != part.end
                    or int(match.group(3)) != total_size
                ):
                    raise RuntimeError(
                        f"part {part.index:03d}: invalid range response "
                        f"status={response.status}, header={content_range!r}"
                    )

                part.path.parent.mkdir(parents=True, exist_ok=True)
                written = current_size
                with part.path.open("ab") as handle:
                    while written < part.size:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        remaining = part.size - written
                        payload = block[:remaining]
                        handle.write(payload)
                        written += len(payload)

            new_size = part.path.stat().st_size
            if new_size == part.size:
                log(f"part {part.index:03d}: complete ({part.size:,} bytes)")
                return part.index, part.size
            if new_size > part.size:
                normalize_part(part)
                return part.index, part.size
            raise IOError(
                f"part {part.index:03d}: response ended at "
                f"{new_size:,}/{part.size:,}"
            )
        except (
            OSError,
            RuntimeError,
            urllib.error.HTTPError,
            urllib.error.URLError,
        ) as exc:
            failures += 1
            normalize_part(part)
            if part.path.exists() and part.path.stat().st_size == part.size:
                return part.index, part.size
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


def assemble(
    parts: list[Part],
    output: Path,
    *,
    total_size: int,
    expected_md5: str | None,
) -> str:
    temporary = output.with_name(output.name + ".assembling")
    digest = hashlib.md5()
    written = 0
    with temporary.open("wb") as destination:
        for part in sorted(parts, key=lambda item: item.index):
            if part.path.stat().st_size != part.size:
                raise RuntimeError(f"Incomplete part before assembly: {part.path}")
            with part.path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    destination.write(block)
                    digest.update(block)
                    written += len(block)
    if written != total_size:
        raise RuntimeError(
            f"Assembled size mismatch: expected {total_size}, got {written}"
        )
    actual_md5 = digest.hexdigest()
    if expected_md5 and actual_md5.lower() != expected_md5.lower():
        raise RuntimeError(
            f"MD5 mismatch for {output.name}: expected {expected_md5}, "
            f"got {actual_md5}"
        )
    os.replace(temporary, output)
    return actual_md5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--md5")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--connections", type=int)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-attempts", type=int, default=40)
    parser.add_argument(
        "--user-agent",
        default="cancer-ml-research/2.0 (bounded range downloader)",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    parts = build_parts(args.output, args.size, max(1, args.workers))
    connections = args.connections or len(parts)
    connections = max(1, min(connections, len(parts)))
    for part in parts:
        normalize_part(part)
    complete_before = sum(
        min(part.path.stat().st_size, part.size)
        if part.path.exists()
        else 0
        for part in parts
    )
    log(
        f"downloading {args.size:,} bytes to {args.output} with "
        f"{len(parts)} parts/{connections} connections; "
        f"resuming at {100 * complete_before / args.size:.2f}%"
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=connections) as pool:
        futures = [
            pool.submit(
                download_part,
                args.url,
                part,
                total_size=args.size,
                timeout=args.timeout,
                max_attempts=args.max_attempts,
                user_agent=args.user_agent,
            )
            for part in parts
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    actual_md5 = assemble(
        parts,
        args.output,
        total_size=args.size,
        expected_md5=args.md5,
    )
    log(f"complete: {args.output} md5={actual_md5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
