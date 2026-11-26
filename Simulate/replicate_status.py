#!/usr/bin/env python3
"""
Show the state of every replicate in a working directory.

    python Simulate/replicate_status.py <working dir>
    python Simulate/replicate_status.py <working dir> --unlock <replicate>

Use --unlock only after confirming that the job holding the replicate has stopped.
Replicates that have never been started are not listed.
"""
import argparse
from pathlib import Path

import records


def describe(record) -> tuple:
    """(status, detail) for one replicate."""
    data = record.data
    holder = record.lock().holder()
    failures = data["failures"]
    last = f"last error ({failures[-1]['stage']}): {failures[-1]['error'].splitlines()[0]}" if failures else ""
    if holder and holder[1] != "dead":
        owner = records.job_label(holder[0]) if holder[0] else "unknown owner"
        return ("RUNNING" if holder[1] == "alive" else "LOCKED (owner state unknown)"), owner
    if data["manual_cleanup"] and any(Path(p).exists() for p in data["manual_cleanup"]):
        return "NEEDS MANUAL CLEANUP", "delete: " + ", ".join(data["manual_cleanup"])
    if data["complete"]:
        return "COMPLETE", "" if data["exported"] else "results not exported yet: rerun to export. " + last
    if not data["stages"] and failures and failures[-1]["category"] == "simulation":
        return "FAILED, cleaned up", "ready to rerun. " + last
    finished = ", ".join(n.rsplit("_", 3)[0] for n in data["stages"]) or "none"
    return "UNFINISHED", f"finished stages: {finished}. {last}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wdir", type=Path)
    parser.add_argument("--unlock", metavar="REPLICATE")
    args = parser.parse_args(argv)
    root = args.wdir / records.RECORDS_DIR
    if not root.is_dir():
        raise SystemExit(f"no records in {args.wdir}")

    if args.unlock:
        if not (root / args.unlock).is_dir():
            raise SystemExit(f"unknown replicate {args.unlock}")
        record = records.ReplicateRecord(args.wdir, args.unlock)
        record.lock().force_release()
        record.event("lock released manually")
        print(f"released the lock on {args.unlock}")
        return

    counts = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        status, detail = describe(records.ReplicateRecord(args.wdir, folder.name))
        counts[status] = counts.get(status, 0) + 1
        print(f"{folder.name:28s} {status:22s} {detail}")
    print("\n" + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
