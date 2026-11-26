#!/usr/bin/env python3
"""
Record analysis results and archived trajectories, so that the tracker can show them.

From an analysis script, after its results have been written:

    from record_results import record_analysis
    record_analysis(wdir, replicates=["35m_k0p661_r0", ...], script=__file__, output_dir=out,
                    results={"osmotic_coefficient": 1.05, "osmotic_coefficient_err": 0.02})

or from the command line, with the results in a json file:

    python Tracking/record_results.py analysis <wdir> --script NAME --results results.json \\
        --replicates 35m_k0p661_r0 35m_k0p661_r1

    python Tracking/record_results.py archive <wdir> <replicate> --file SOURCE ARCHIVED_COPY [--file ...]

Each entry remembers which production run it belongs to. If that run is redone, the tracker shows the
analysis as outdated.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Simulate"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import records   # noqa: E402
import track     # noqa: E402


def _complete_record(wdir, name):
    record = records.ReplicateRecord(wdir, name)
    if not record.data["complete"]:
        raise ValueError(f"{name} in {wdir} is not a complete replicate")
    return record


def record_analysis(wdir, replicates, results, script, output_dir=None, per_replicate=None, label=None):
    """results: values for this set of replicates; per_replicate: {replicate: {name: value}} (optional).

    Use plain numbers or short strings: each one becomes a column analysis_<name> in the tracker.
    """
    if not replicates:
        raise ValueError("no replicates given")
    unknown = set(per_replicate or {}) - set(replicates)
    if unknown:
        raise ValueError(f"per_replicate has replicates that were not listed: {sorted(unknown)}")
    used = {name: dict(production_sha256=track.production_hash(_complete_record(wdir, name)))
            for name in replicates}
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S%f")
    entry = dict(recorded=datetime.datetime.now().isoformat(), script=Path(script).name,
                 output_dir=str(output_dir) if output_dir else None, replicates=used,
                 results=results, per_replicate=per_replicate or {})
    json.dumps(entry)                      # fail before writing if a value cannot be saved
    folder = Path(wdir) / "analysis_records"
    folder.mkdir(exist_ok=True)
    path = folder / f"{stamp}_{label or Path(script).stem}.json"
    records.write_json(path, entry)
    return path


def record_archive(wdir, replicate, files):
    """files: [(source, archived copy)]. Recorded only if every copy is byte-for-byte identical."""
    if not files:
        raise ValueError("no files given")
    record = _complete_record(wdir, replicate)
    verified = []
    for source, copy in files:
        digest = records.sha256(source)
        if records.sha256(copy) != digest:
            raise ValueError(f"archived copy differs from the source: {copy}")
        verified.append(dict(source=str(source), archived=str(copy), sha256=digest))
    entry = dict(recorded=records.now(), production_sha256=track.production_hash(record),
                 location=str(Path(files[0][1]).parent), files=verified)
    records.write_json(record.dir / "archive.json", entry)
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analysis")
    analysis.add_argument("wdir", type=Path)
    analysis.add_argument("--replicates", nargs="+", required=True)
    analysis.add_argument("--results", type=Path, required=True, help="json object of name: value")
    analysis.add_argument("--script", required=True)
    analysis.add_argument("--output_dir")
    archive = commands.add_parser("archive")
    archive.add_argument("wdir", type=Path)
    archive.add_argument("replicate")
    archive.add_argument("--file", nargs=2, action="append", required=True, metavar=("SOURCE", "ARCHIVED_COPY"))
    args = parser.parse_args(argv)
    if args.command == "analysis":
        print(record_analysis(args.wdir, args.replicates, records.read_json(args.results), args.script,
                              args.output_dir))
    else:
        record_archive(args.wdir, args.replicate, args.file)
        print(f"archive of {args.replicate} verified and recorded")


if __name__ == "__main__":
    main()
