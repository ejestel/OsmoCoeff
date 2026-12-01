"""Fixtures for the FBP tests: a synthetic salt data file, written here at import (it does not depend on any
setup program). The numbers are test values that the tests check against; they are not a recommended design."""
import atexit
import shutil
import tempfile
from pathlib import Path

BOX = dict(lx=4.8, ly=4.8, lz=14.4, area=23.04, volume_nm3=331.776, n_water=11089, temperature=298.15,
           reference_temperature=298.15, k_HP=0.6606492479786179, delta_z_FBP=2.4277779652589224,
           k_FBP_wall=4184.0, z_center=7.2)
MOLALITIES = [0.1, 0.5, 1.0, 1.4, 2.0, 2.5, 3.0, 3.5, 4.0]
N_PAIRS_AT_3_5 = 236

TEXT = '''"""Synthetic salt data for the FBP tests."""
from dataclasses import dataclass

BOX = {box!r}


@dataclass(frozen=True)
class SaltData:
    salt: str
    molality: float
    osmotic_coefficient: float
    density: float
    num_particles: int
    k_HP: float
    delta_z_FBP: float
    k_FBP_wall: float

    @property
    def molarity(self) -> float:
        return 1000.0 * self.molality * self.density / (1000.0 + self.molality * MOLAR_MASS[self.salt])


def lookup(salt, molality, tol=1e-6):
    for d in salt_infos:
        if d["salt"] == salt and abs(d["molality"] - molality) < tol and d["num_particles"] > 0:
            return SaltData(**d)
    raise KeyError(f"{{salt}} at {{molality}} mol/kg not in the test salt data")


MOLAR_MASS = {{"NaCl": 58.443}}
VANT_HOFF = {{"NaCl": 2}}
salt_infos = {rows!r}
'''

_folder = Path(tempfile.mkdtemp(prefix="fbp_tests_"))
atexit.register(shutil.rmtree, _folder, ignore_errors=True)
SALT_DATA = str(_folder / "salt_data_test.py")
Path(SALT_DATA).write_text(TEXT.format(box=BOX, rows=[
    dict(salt="NaCl", molality=m, osmotic_coefficient=1.0, density=1.0 + 0.04 * m,
         num_particles=round(N_PAIRS_AT_3_5 * m / 3.5), k_HP=BOX["k_HP"], delta_z_FBP=BOX["delta_z_FBP"],
         k_FBP_wall=BOX["k_FBP_wall"]) for m in MOLALITIES]))
