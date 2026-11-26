"""
Copy a finished replicate's results to <working dir>/result_files/<ktag>_<mi>m/ :
topology PDB, XTC trajectory (checked against the DCD), wall-force records and restraint metadata.
"""
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import checks

LOGGER = logging.getLogger(__name__)


def result_paths(wdir, mi, ktag, replicate):
    folder = Path(wdir) / "result_files" / f"{ktag}_{mi}m"
    return folder, dict(
        pdb=folder / f"md{mi}m_r{replicate}.pdb",
        xtc=folder / f"md{mi}m_r{replicate}.xtc",
        wall_prod=folder / f"md{mi}m_r{replicate}_wallforce.csv",
        wall_npt=folder / f"eq{mi}m_r{replicate}_wallforce.csv",
        metadata=folder / f"restraint_metadata_{mi}m_r{replicate}.json",
    )


def _mdconvert():
    beside_python = Path(sys.executable).with_name("mdconvert")
    return str(beside_python) if beside_python.exists() else "mdconvert"


def convert_dcd_to_xtc(dcd, xtc, topology_pdb):
    tmp = xtc.with_name(f".{xtc.stem}.{os.getpid()}.partial.xtc")
    command = [_mdconvert(), "-f", "-o", str(tmp), "-t", str(topology_pdb), str(dcd)]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise checks.OutputCheckError(f"mdconvert failed for {dcd}: {result.stderr.strip()[-2000:]}")
        os.replace(tmp, xtc)
    finally:
        if tmp.exists():
            tmp.unlink()


def export_replicate(record, wdir, mi, ktag, replicate, postfix, n_atoms, n_frames):
    folder, dest = result_paths(wdir, mi, ktag, replicate)
    folder.mkdir(parents=True, exist_ok=True)
    wdir = Path(wdir)
    prod = wdir / f"prod_sim_{postfix}"
    npt = wdir / f"equil_sim_NPT_{postfix}"
    dcd = prod / f"prod_sim_{postfix}_trajectory.dcd"

    boxes = checks.read_dcd_boxes(dcd, n_atoms, n_frames)
    for path in dest.values():
        record.mark_created(path)
    shutil.copy2(prod / f"prod_sim_{postfix}_topology.pdb", dest["pdb"])
    convert_dcd_to_xtc(dcd, dest["xtc"], dest["pdb"])
    checks.check_xtc_matches_dcd(dest["xtc"], boxes)
    optional = (
        (prod / f"prod_sim_{postfix}_wallforce.csv", dest["wall_prod"]),
        (npt / f"equil_sim_NPT_{postfix}_wallforce.csv", dest["wall_npt"]),
        (wdir / f"restraint_metadata_{mi}m_{ktag}_r{replicate}.json", dest["metadata"]),
    )
    for source, target in optional:
        if source.exists():
            shutil.copy2(source, target)
    LOGGER.info(f"results exported to {folder}")
