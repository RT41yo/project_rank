"""Run a sequence of ViT manifests under the host's systemd/cgroup RAM guard."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

GIB = 1024 ** 3
LIMITS = {"memory.high": 5 * GIB, "memory.max": 8 * GIB, "memory.swap.max": 0}


def checked_cgroup() -> Path:
    relative = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                    if line.startswith("0::"))
    path = Path("/sys/fs/cgroup") / relative.lstrip("/")
    for name, value in LIMITS.items():
        if (path / name).read_text().strip() != str(value):
            raise RuntimeError(f"{name} is not set as required; refusing to start training")
    return path


def memory_snapshot(cgroup: Path) -> dict:
    available = next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return {
        "time": datetime.now(timezone.utc).isoformat(), "host_available_bytes": int(available) * 1024,
        "cgroup_current_bytes": int((cgroup / "memory.current").read_text()),
        "cgroup_peak_bytes": int((cgroup / "memory.peak").read_text()),
        "memory_events": {key: int(value) for key, value in
                          map(str.split, (cgroup / "memory.events").read_text().splitlines())},
    }


def run_guarded(
    manifests: list[Path], artifact_dir: Path, publish_dir: Path, *, final_test_sha256: str | None = None,
) -> dict:
    if final_test_sha256 is not None and len(manifests) != 1:
        raise ValueError("The final test queue takes exactly one frozen manifest")
    cgroup = checked_cgroup()
    if memory_snapshot(cgroup)["host_available_bytes"] < 10 * GIB:
        raise RuntimeError("Less than 10 GiB available at startup; refusing to start training")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with (artifact_dir / "queue.log").open("x", buffering=1) as log, \
            (artifact_dir / "memory.jsonl").open("x", buffering=1) as memory:
        lowest: int | None = None
        low_samples = 0

        def sample() -> dict:
            nonlocal lowest, low_samples
            metrics = memory_snapshot(cgroup)
            memory.write(json.dumps(metrics) + "\n")
            available = metrics["host_available_bytes"]
            lowest = available if lowest is None else min(lowest, available)
            low_samples = low_samples + 1 if available < 3 * GIB else 0
            return metrics

        for manifest in manifests:
            if sample()["host_available_bytes"] < 10 * GIB:
                raise RuntimeError(f"Less than 10 GiB available before {manifest}; stopping queue")
            print(f"Starting {manifest}", file=log, flush=True)
            command = [
                sys.executable, "-u", "-m", "project_rank.run_vit_study",
                "--manifest", str(manifest), "--publish-dir", str(publish_dir),
            ] if final_test_sha256 is None else [
                sys.executable, "-u", "-m", "project_rank.run_vit_final_test",
                "--manifest", str(manifest), "--manifest-sha256", final_test_sha256,
                "--output-dir", str(artifact_dir / "evaluations"),
            ]
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    try:
                        code = child.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        sample()
                        if low_samples >= 2:
                            raise RuntimeError("Host available RAM below 3 GiB on two consecutive samples")
                sample()
                if code:
                    raise RuntimeError(f"Study failed (exit {code}); see {artifact_dir / 'queue.log'}")
            except BaseException as exc:
                print(f"Queue stopped: {exc}", file=log, flush=True)
                if child.returncode is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                raise
        summary = {**sample(), "lowest_host_available_bytes_sampled": lowest,
                   "completed_manifests": [str(path) for path in manifests]}
        (artifact_dir / "memory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("Guarded queue complete.", file=log, flush=True)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen ViT manifests sequentially with a RAM guard")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--publish-dir", type=Path, default=Path("reports/data/vit"))
    parser.add_argument("--final-test-sha256", help="Explicitly run final test with this exact manifest hash")
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(run_guarded(args.manifests, args.artifact_dir, args.publish_dir,
                                 final_test_sha256=args.final_test_sha256)), flush=True)


if __name__ == "__main__":
    main()
