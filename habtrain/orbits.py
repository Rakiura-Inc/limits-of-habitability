"""Plumbing for the Gaia and radial velocity project.

The catalog of accelerations, iota Draconis's public velocities and published orbit, and a seed
for orbitize!'s sampler. The orbit fits themselves are written out
in the notebooks with orbitize!'s own calls.

orbitize! (Blunt et al. 2020, AJ 159, 89) is an optional install: pip install "habtrain[orbits]".
Everything here imports it only when needed.

    Catalog of accelerations   Brandt 2021, ApJS 254, 42 (HGCA_vEDR3.fits, from the journal or the author)
    iota Dra, APF velocities   Hill et al. 2021, AJ 162, 211          VizieR J/AJ/162/211
    iota Dra, Lick velocities  Butler et al. 2006, ApJ 646, 505       VizieR J/ApJ/646/505
"""

from __future__ import annotations

import functools
import hashlib
import io
import tarfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .data import fetch, parse_number, parse_text, read_fixed_width

MJUP_IN_MSUN = 9.547919e-4  # Jupiter's mass in solar masses (IAU 2015)
MJD_OFFSET = 2400000.5  # modified Julian date = Julian date minus this

# The Hipparcos-Gaia Catalog of Accelerations, EDR3 edition: Brandt 2021, ApJS 254, 42
# (doi:10.3847/1538-4365/abf93c). Public; cite the paper when you use it. The same file, byte for
# byte, comes from two places: the paper's FITS supplement at the journal, and the author's own page
# (the address the arXiv listing gives). It is used only if it matches this checksum.
HGCA_FILE = "HGCA_vEDR3.fits"
HGCA_SHA256 = "23684d583baaa236775108b360c650e79770a695e16914b1201f290c1826065c"
HGCA_SOURCES = (
    ("the journal", "https://content.cld.iop.org/journals/0067-0049/254/2/42/1/apjsabf93c_table4.tar.gz"),
    ("the author's page", "https://www.physics.ucsb.edu/~tbrandt/HGCA_vEDR3.fits"),
)
PUBLISHED_B_CSV = Path(__file__).parent / "published" / "iota_dra_b.csv"

# iota Draconis (HIP 75458). Star mass from asteroseismology and parallax from Gaia EDR3, both as
# Hill et al. 2021 and the catalog of accelerations give them.
IOTA_DRA = {"hip": 75458, "star_mass": 1.54, "star_mass_err": 0.09, "parallax": 32.5239, "parallax_err": 0.131}

# iota Dra b's period, periastron time and the STAR's argument of periastron (radians), from
# Hill et al. 2021, table 3. orbitize! wants the companion's angle, which is this plus pi.
B_PERIOD_DAYS = 510.855
B_PERIASTRON_JD = 2452014.19
B_OMEGA_STAR = 1.5696

# Butler et al. 2006, table 1: byte ranges from its CDS ReadMe (J/ApJ/646/505). One row per velocity.
LICK_LAYOUT = {
    "star": (0, 11, parse_text),
    "JD": (12, 26, parse_number),
    "RV": (27, 34, parse_number),  # m/s
    "error": (35, 40, parse_number),  # m/s
}
APF_COLUMNS = 3  # Hill et al. 2021, table 1: JD, velocity and its error (m/s), separated by spaces


def iota_dra_tables() -> pd.DataFrame:
    """Every public velocity of iota Dra, as the two papers publish them.

    Columns: jd (Julian date), rv_ms and error_ms (m/s), telescope ("lick" or "apf"). gaia_03
    turns them into the units orbitize! reads.
    """
    rows = []
    for line in fetch("J/ApJ/646/505/table1.dat").decode().splitlines():  # Lick, 2000 to 2005, many stars
        lick = read_fixed_width(line, LICK_LAYOUT)
        if lick["star"] == "iota Dra":
            rows.append((lick["JD"], lick["RV"], lick["error"], "lick"))
    for line in fetch("J/AJ/162/211/table1.dat").decode().splitlines():  # APF, 2018 to 2021, iota Dra only
        parts = line.split()
        if len(parts) < APF_COLUMNS:
            continue  # a blank line
        rows.append((float(parts[0]), float(parts[1]), float(parts[2]), "apf"))
    return pd.DataFrame(rows, columns=["jd", "rv_ms", "error_ms", "telescope"])


def published_iota_dra_b() -> pd.DataFrame:
    """iota Dra b from velocities alone, as Hill et al. 2021 table 3 gives it.

    Columns: quantity, value, minus, plus, unit, source.
    """
    return pd.read_csv(PUBLISHED_B_CSV)


def _plain_value(cell):
    """A FITS cell as a plain Python value where it has one."""
    if hasattr(cell, "item"):
        return cell.item()
    return cell


def _catalog_from(url: str) -> bytes:
    """The catalog's bytes from one source. The journal sends it inside a tar archive."""
    raw = data._read_url(url)  # a .tar.gz arrives already unzipped, as a plain tar
    if not url.endswith(".tar.gz"):
        return raw
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        member = archive.extractfile(HGCA_FILE)
        if member is None:
            msg = f"{HGCA_FILE} is not a file in the archive"
            raise tarfile.TarError(msg)
        return member.read()


def hgca_path() -> Path:
    """Where the catalog of accelerations is kept, downloading it the first time (about 20 MB)."""
    path = Path(data.CACHE) / HGCA_FILE
    if path.exists():
        return path
    print("Downloading the catalog of accelerations (about 20 MB), once...")
    problems = []
    for name, url in HGCA_SOURCES:
        try:
            raw = _catalog_from(url)
        except (*data.DOWNLOAD_ERRORS, tarfile.TarError, KeyError) as error:
            problems.append(f"{name} ({error})")
            continue
        if hashlib.sha256(raw).hexdigest() != HGCA_SHA256:
            problems.append(f"{name} (not the expected file)")
            continue
        if problems:
            print(f"Could not get the catalog from {HGCA_SOURCES[0][0]}, so it came from {name}. It is the same file.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return path
    msg = (
        f"Could not download the catalog of accelerations from {' or '.join(problems)}. "
        "Check your connection and run the cell again."
    )
    raise RuntimeError(msg)


def hgca_row(hip: int) -> dict | None:
    """One star's entry in the catalog of accelerations (EDR3 edition), or None if it is not there."""
    from astropy.io import fits

    with fits.open(hgca_path()) as catalog:
        table = catalog[1].data
        rows = table[table["hip_id"] == hip]
        if len(rows) == 0:
            return None
        row = {name: _plain_value(rows[0][name]) for name in table.columns.names}
    # The catalog calls its chi-square "chisq". The notebooks use "chi2", VizieR's name for it.
    row["chi2"] = row.pop("chisq")
    return row


# The three measurements of a star's motion, in time order: (column suffix, label, colour).
_MOTIONS = (
    ("hip", "Hipparcos, 1991", "#3b6ea5"),
    ("hg", "average, 1991 to 2016", "#555"),
    ("gaia", "Gaia, 2016", "#d1495b"),
)


def plot_proper_motions(row: dict, name: str):
    """A star's motion across the sky, three ways.

    Hipparcos (1991), Gaia (2016), and the average over the 25 years between them. If they
    disagree, something is pulling the star.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=110)
    for ax, component, direction in zip(axes, ("pmra", "pmdec"), ("east-west", "north-south"), strict=True):
        average = row[f"{component}_hg"]  # show differences from the 25-year average
        for i, (suffix, _, colour) in enumerate(_MOTIONS):
            value, error = row[f"{component}_{suffix}"], row[f"{component}_{suffix}_error"]
            ax.errorbar([i], [value - average], yerr=[error], fmt="o", ms=7, capsize=4, color=colour)
        ax.axhline(0, color="#999", lw=0.8, ls="--")
        ax.set_xticks(range(len(_MOTIONS)), [label for _, label, _ in _MOTIONS], fontsize=8.5)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylabel("Motion minus the 25-year average (mas per year)")
        ax.set_title(f"{name}: {direction} motion", fontsize=10.5)
    fig.text(
        0.01,
        0.005,
        "Data: Brandt 2021, Hipparcos-Gaia Catalog of Accelerations (EDR3), ApJS 254, 42.",
        fontsize=7,
        color="#666",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def seed_orbitize(seed: int) -> None:
    """Make the next orbitize! MCMC run give the same answer every time, so it matches the worked answer.

    orbitize! draws its walkers' starting points from numpy's shared random numbers, which
    np.random.seed fixes. With two or more temperatures it hands the run to ptemcee, which makes
    its own random numbers and has no seed option, so this gives it seeded ones. Call it just
    before sampler.MCMC(...).
    """
    import ptemcee
    from orbitize import sampler

    np.random.seed(seed)
    seeded = np.random.RandomState(seed)
    sampler.ptemcee = types.SimpleNamespace(Sampler=functools.partial(ptemcee.Sampler, random=seeded))
