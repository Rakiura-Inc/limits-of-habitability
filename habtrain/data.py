"""Fetch and parse the public data releases the notebooks use.

Every table is the file VizieR publishes, checked against the SHA-256 recorded in `archive_files.csv`,
and cached in `data/` next to the notebook the first time it is needed. Each file has two sources,
tried in order, and a copy is used only if it is the recorded file:

    Habitable zone catalog    Hill et al. 2023, AJ 165, 34            journal, then CDS (VizieR J/AJ/165/34)
    Activity cycles           Isaacson et al. 2024, ApJS 274, 35      journal, then CDS (VizieR J/ApJS/274/35)
    TESS-Keck Survey release  Polanski et al. 2024, ApJS 272, 32      CDS, then VizieR at Harvard (J/ApJS/272/32)
    iota Dra, APF velocities  Hill et al. 2021, AJ 162, 211           journal, then CDS (VizieR J/AJ/162/211)
    iota Dra, Lick velocities Butler et al. 2006, ApJ 646, 505        journal, then CDS (VizieR J/ApJ/646/505)

The journal's machine-readable table is the file VizieR mirrors with a header on top, so the
header comes off before the checksum is checked. Butler et al. 2006 needs two more changes CDS made
when it took the table in: the full Julian date, and three star names. The TESS-Keck Survey release
has no machine-readable table at the journal; the VizieR service at Harvard serves the same rows.
For the velocities that is the CDS file byte for byte. For table6 VizieR prints the numbers in its
own format, so that copy has its own checksum (`Source.sha256`) and holds the same values.

Set HABTRAIN_SKIP_CDS=1 to leave CDS out, as CI does to prove every file has a working second source.

Star properties come from the NASA Exoplanet Archive, with `planets.csv` as the offline copy.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .constants import BTJD

CDS = "https://cdsarc.cds.unistra.fr/ftp/"
CDS_NAME = "the CDS archive"
JOURNAL = "https://content.cld.iop.org/journals/"  # supplementary files of AJ, ApJ and ApJS, at IOP Publishing
# The VizieR mirror at Harvard (CfA). Its ftp area does not hold the journal catalogs (J/...), but its
# query service does.
HARVARD = "https://vizier.cfa.harvard.edu/viz-bin/"
HARVARD_NAME = "the VizieR mirror at Harvard"
DOWNLOAD_TIMEOUT_SECONDS = 20  # how long to wait for an archive that does not answer
DOWNLOAD_RETRY_WAIT_SECONDS = 2  # a source that did not answer is asked once more after this wait
ARCHIVE_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
ARCHIVE_TIMEOUT_SECONDS = 30  # the NASA archive answers a query more slowly than CDS sends a file
ARCHIVE_RETRY_WAITS = (2, 5)  # seconds to wait before asking the archive again after a failed answer
CACHE = os.environ.get("HABTRAIN_DATA", "data")
PLANETS_CSV = Path(__file__).with_name("planets.csv")
ARCHIVE_FILES_CSV = Path(__file__).with_name("archive_files.csv")


def _recorded_checksums() -> dict[str, str]:
    """The SHA-256 of every archive file the notebooks read (gzipped files: of the unzipped bytes)."""
    table = pd.read_csv(ARCHIVE_FILES_CSV)
    return dict(zip(table.path, table.sha256, strict=True))


SHA256 = _recorded_checksums()

JD_2000 = 2451544.5  # 2000 January 1, 0h UT
JD_2005 = 2453371.5  # 2005 January 1, 0h UT
ACTIVITY_JD_OFFSET = 2440000.0  # the activity table stores BJD minus this

# How far apart two stars are on the star map: 0.1 in colour counts as much as 0.05 in activity.
COLOUR_SCALE = 0.1
ACTIVITY_SCALE = 0.05


def _cache_path(path: str) -> Path:
    return Path(CACHE) / path.replace("/", "_").removesuffix(".gz")


# What a download that fails raises: no connection, a timeout, an HTTP error, or a cut-off reply.
DOWNLOAD_ERRORS = (OSError, http.client.HTTPException)


def _read_url(url: str) -> bytes:
    """The bytes at `url`, gzip already unpacked when the file name ends in .gz."""
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed archive URLs
        raw = response.read()
    if url.endswith(".gz"):
        raw = gzip.decompress(raw)
    return raw


# ---------------------------------------------------------------- turning a source's file into the archive file


def _as_is(raw: bytes) -> bytes:
    return raw


def _journal_rows(raw: bytes) -> list[bytes]:
    """The data lines of a journal machine-readable table, without the trailing spaces CDS removes.

    The header (title, authors, byte-by-byte description, notes) ends with a line of dashes.
    """
    lines = raw.split(b"\n")
    rules = [i for i, line in enumerate(lines) if line.strip() and not line.strip().strip(b"-")]
    if not rules:
        msg = "no header in the machine-readable table"
        raise ValueError(msg)
    return [line.rstrip() for line in lines[rules[-1] + 1 :] if line.strip()]


def _journal_table(raw: bytes) -> bytes:
    """A journal machine-readable table as VizieR publishes it: the data lines only."""
    return b"".join(line + b"\n" for line in _journal_rows(raw))


# Butler et al. 2006, table 1: the journal gives JD minus 2,440,000 in bytes 14-25 after a 12-byte name;
# VizieR gives the full JD in bytes 13-26, and spells three star names differently.
BUTLER_JD_OFFSET = Decimal(2440000)
BUTLER_NAMES = {b"{pi} Men": b"pi Men", b"{rho} Ind": b"rho Ind", b"{tau}^1^ Gru": b"tau01 Gru"}
BUTLER_NAME_WIDTH = 12


def _butler_table(raw: bytes) -> bytes:
    """Butler et al. 2006 table 1 from the journal, rebuilt as VizieR publishes it."""
    rows = []
    for line in _journal_rows(raw):
        name = line[:BUTLER_NAME_WIDTH].rstrip()
        name = BUTLER_NAMES.get(name, name).ljust(BUTLER_NAME_WIDTH)
        try:
            jd = Decimal(line[13:25].decode()) + BUTLER_JD_OFFSET
        except ArithmeticError as error:  # decimal's InvalidOperation: not a date
            msg = f"not a Julian date in Butler et al. 2006 table 1: {line[13:25]!r}"
            raise ValueError(msg) from error
        rows.append(name + f"{jd:14.6f}".encode() + line[25:] + b"\n")
    return b"".join(rows)


def _vizier_rows(raw: bytes) -> tuple[list[str], str]:
    """The rows of a VizieR query answer and its last rule line. The rows end at #END#, if there is one.

    A cut-off answer has fewer rows, so it fails the checksum.
    """
    lines = raw.decode("latin-1").split("\n")
    rules = [i for i, line in enumerate(lines) if line.startswith("--------")]
    if not rules:
        msg = "not a VizieR table"
        raise ValueError(msg)
    rows = []
    for line in lines[rules[-1] + 1 :]:
        if line.startswith("#END#"):
            break
        if line.strip():
            rows.append(line)
    return rows, lines[rules[-1]]


def _vizier_text(raw: bytes) -> bytes:
    """A table from VizieR's query service as plain text, rebuilt as the CDS file: the rows without
    VizieR's record number, which is the first column."""
    rows, rule = _vizier_rows(raw)
    record_number_width = len(rule.split(" ")[0]) + 1
    return "".join(row[record_number_width:].rstrip() + "\n" for row in rows).encode("latin-1")


def _vizier_cells(raw: bytes) -> bytes:
    """J/ApJS/272/32 table6 from VizieR's query service as tab-separated values, rebuilt with a "|"
    between cells as in the CDS file (record number left out, "TOI" put back in front)."""
    rows, _ = _vizier_rows(raw)
    return "".join("TOI " + "|".join(row.split("\t")[1:]) + "\n" for row in rows).encode("latin-1")


class Source(NamedTuple):
    """One place an archive file can come from."""

    name: str  # how the message to the member names it
    url: str
    rebuild: Callable[[bytes], bytes] = _as_is  # turns the file at url into the archive file
    sha256: str | None = None  # the rebuilt file's checksum, when it is not the CDS file byte for byte


def _journal(name: str, path: str, rebuild: Callable[[bytes], bytes] = _journal_table) -> Source:
    return Source(f"the journal ({name})", JOURNAL + path, rebuild)


def _harvard(table: str, form: str, rebuild: Callable[[bytes], bytes], sha256: str | None = None) -> Source:
    url = f"{HARVARD}asu-{form}?-source={table}&-out.max=unlimited&-out.all"
    return Source(HARVARD_NAME, url, rebuild, sha256)


# The second source of every archive file. CDS comes after the journal: the journal's copy is the same
# file from the publisher's server, and CDS was out of service in December 2026, so asking it first
# would only slow members down while it is. For the TESS-Keck Survey release CDS still comes first,
# since its table6 is the exact file and Harvard's is a reprint.
SECOND_SOURCES = {
    "J/AJ/165/34/table1.dat": _journal("AJ", "1538-3881/165/2/34/revision1/ajaca1c0t1_mrt.txt"),
    "J/ApJS/274/35/table2.dat": _journal("ApJS", "0067-0049/274/2/35/revision1/apjsad676ct2_mrt.txt"),
    "J/ApJS/274/35/table3.dat.gz": _journal("ApJS", "0067-0049/274/2/35/revision1/apjsad676ct3_mrt.txt"),
    "J/ApJS/274/35/table4.dat": _journal("ApJS", "0067-0049/274/2/35/revision1/apjsad676ct4_mrt.txt"),
    "J/ApJS/272/32/tksxxrvs.dat": _harvard("J/ApJS/272/32/tksxxrvs", "txt", _vizier_text),
    "J/ApJS/272/32/table6.dat": _harvard(
        "J/ApJS/272/32/table6",
        "tsv",
        _vizier_cells,
        sha256="45ff576884c8206523c09a22c9f56964806c2782ba3f44871a20e643512bc350",
    ),
    "J/AJ/162/211/table1.dat": _journal("AJ", "1538-3881/162/5/211/revision1/ajac1b31t1_mrt.txt"),
    "J/ApJ/646/505/table1.dat": _journal("ApJ", "0004-637X/646/1/505/revision1/datafile1.txt", _butler_table),
}


def sources(path: str) -> list[Source]:
    """Where an archive file can come from, in the order fetch tries them (CDS left out if HABTRAIN_SKIP_CDS=1)."""
    cds = [] if os.environ.get("HABTRAIN_SKIP_CDS") == "1" else [Source(CDS_NAME, CDS + path)]
    second = SECOND_SOURCES.get(path)
    if second is None:
        return cds
    if second.url.startswith(JOURNAL):
        return [second, *cds]
    return [*cds, second]


def accepted_checksums(path: str) -> set[str]:
    """The checksums a copy of `path` may have: the CDS file's, and a reprint's own where it has one."""
    accepted = {SHA256[path]} if path in SHA256 else set()
    second = SECOND_SOURCES.get(path)
    if second is not None and second.sha256:
        accepted.add(second.sha256)
    return accepted


def _matches_record(path: str, raw: bytes) -> bool:
    """True when the file is the recorded one (or a recorded reprint of it), or when none is recorded."""
    accepted = accepted_checksums(path)
    return not accepted or hashlib.sha256(raw).hexdigest() in accepted


def _worth_asking_again(error: BaseException) -> bool:
    """False when the server answered no (such as 404), which asking again will not change."""
    return not isinstance(error, urllib.error.HTTPError) or error.code >= 500  # noqa: PLR2004 - server errors


def _silent(error: BaseException) -> bool:
    """True when the server did not answer at all: no connection, or a timeout."""
    return isinstance(error, OSError) and not isinstance(error, urllib.error.HTTPError)


_silent_hosts: set[str] = set()  # servers that did not answer this session: not asked again


def _download(source: Source) -> bytes:
    """The rebuilt file from one source, asking once more if the server did not answer or had an error."""
    host = urllib.parse.urlsplit(source.url).netloc
    if host in _silent_hosts:
        msg = "did not answer earlier"
        raise OSError(msg)
    for wait in (DOWNLOAD_RETRY_WAIT_SECONDS, None):
        try:
            return source.rebuild(_read_url(source.url))
        except DOWNLOAD_ERRORS as error:
            if wait is not None and _worth_asking_again(error):
                time.sleep(wait)
                continue
            if _silent(error):
                _silent_hosts.add(host)
            raise
    raise AssertionError  # unreachable: the last attempt either returns or raises


def fetch(path: str) -> bytes:
    """The bytes of one archive file (gzip already unpacked), from the cache or the first source that has it.

    A copy is used only if it is the recorded file. The one exception is a changed file from CDS when
    no source has the recorded one: CDS may have reissued it, so it loads, with a note.
    """
    local = _cache_path(path)
    if local.exists():
        return local.read_bytes()
    tried = sources(path)
    problems = []
    changed = None
    for source in tried:
        try:
            raw = _download(source)
        except (*DOWNLOAD_ERRORS, ValueError) as error:
            problems.append(f"{source.name} ({error})")
            continue
        if not _matches_record(path, raw):
            problems.append(f"{source.name} (not the file this notebook was written against)")
            if source.name == CDS_NAME:
                changed = raw
            continue
        if problems:
            print(f"Could not get {path} from {tried[0].name}, so it came from {source.name}. It is the same table.")
        break
    else:
        if changed is None:
            msg = (
                f"Could not download {path} from {' or '.join(problems)}. Check your connection and run the cell again."
            )
            raise RuntimeError(msg)
        print(f"Note: {path} differs from the copy this notebook was written against. It still loads.")
        raw = changed
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(raw)
    return raw


def _lines(path: str) -> list[str]:
    return fetch(path).decode("latin-1").splitlines()


def parse_number(cell: str) -> float:
    """A number from a table cell, or nan when the cell is blank or not a number."""
    try:
        return float(cell.strip())
    except ValueError:
        return np.nan


def parse_text(cell: str) -> str:
    return cell.strip()


def parse_flag(cell: str) -> int:
    """1 for a cell holding the flag 1, else 0 (the catalog leaves unflagged cells blank)."""
    return 1 if cell.strip() == "1" else 0


def read_fixed_width(line: str, layout: dict) -> dict:
    """One row of a fixed-width table: layout maps each column name to (start, end, parser)."""
    return {name: parse(line[start:end]) for name, (start, end, parse) in layout.items()}


# ---------------------------------------------------------------- habitable zone catalog

# Byte ranges of the catalog's columns (CDS ReadMe for J/AJ/165/34), in the order the table shows them.
CATALOG_LAYOUT = {
    "Planet": (0, 18, parse_text),
    "Mass": (24, 31, parse_number),
    "f_Mass": (49, 50, parse_flag),
    "l_Mass": (21, 23, parse_text),
    "Rad": (51, 56, parse_number),
    "f_Rad": (71, 72, parse_flag),
    "Per": (73, 81, parse_number),
    "a": (82, 93, parse_number),
    "e": (94, 101, parse_number),
    "S": (102, 108, parse_number),
    "CHZ": (135, 138, parse_number),
    "OHZ": (139, 142, parse_number),
    "TSM": (143, 148, parse_number),
    "K": (149, 154, parse_number),
    "Mstar": (155, 159, parse_number),
    "Rstar": (160, 165, parse_number),
    "Teff": (166, 170, parse_number),
    "Vmag": (190, 196, parse_number),
}


def load_catalog() -> pd.DataFrame:
    """Every known planet that spends time in its star's habitable zone (328 rows).

    f_Mass and f_Rad are 1 where the value was estimated from a mass-radius relation
    (Chen and Kipping 2017) rather than measured. l_Mass is "<=" or ">=" where the mass is only a limit.
    """
    rows = [read_fixed_width(line, CATALOG_LAYOUT) for line in _lines("J/AJ/165/34/table1.dat")]
    return pd.DataFrame(rows)


SMALL_RADIUS_EARTH = 2  # notebook 1's "small": under 2 Earth radii
WHOLE_ORBIT_PERCENT = 100  # CHZ and OHZ are the percentage of the orbit spent in the zone


def small_hz_planets(cat: pd.DataFrame) -> pd.DataFrame:
    """Planets under 2 Earth radii that stay in the optimistic zone their whole orbit."""
    return cat[(cat.Rad < SMALL_RADIUS_EARTH) & (cat.OHZ == WHOLE_ORBIT_PERCENT)]


# ---------------------------------------------------------------- activity cycles

ACTIVITY_SERIES_LAYOUT = {"Name": (0, 12, parse_text), "BJD": (24, 33, parse_number), "S": (34, 41, parse_number)}

ACTIVITY_SUMMARY_LAYOUT = {
    "Name": (0, 12, parse_text),
    "Smed": (28, 34, parse_number),
    "SSD": (35, 42, parse_number),
    "Nobs": (43, 47, parse_number),
    "BV": (48, 53, parse_number),
    "logRhk": (54, 60, parse_number),
}


def load_activity_series() -> pd.DataFrame:
    """52,372 S-value measurements of 710 stars (Keck HIRES, 2005 to 2023; the file starts in late 2004).

    Columns: Name, BJD, S.
    """
    rows = [read_fixed_width(line, ACTIVITY_SERIES_LAYOUT) for line in _lines("J/ApJS/274/35/table3.dat.gz")]
    df = pd.DataFrame(rows, columns=list(ACTIVITY_SERIES_LAYOUT))
    df["BJD"] += ACTIVITY_JD_OFFSET
    return df


def load_activity_summary() -> pd.DataFrame:
    """One line per star: typical activity, how much it varies, colour, and how often it was observed.

    Columns: Name, Smed (typical S-value), SSD (spread of its S-values), Nobs, BV (colour: bigger
    is redder and cooler), logRhk (activity scaled so stars of different colours compare),
    variation (SSD as a percentage of Smed).
    """
    rows = [read_fixed_width(line, ACTIVITY_SUMMARY_LAYOUT) for line in _lines("J/ApJS/274/35/table2.dat")]
    df = pd.DataFrame(rows)
    df["variation"] = 100 * df.SSD / df.Smed
    return df


def nearest_stars(summary: pd.DataFrame, bv: float, logrhk: float, n: int = 5) -> pd.DataFrame:
    """The n stars closest to a spot on the star map (colour bv, activity logrhk)."""
    distance = np.hypot((summary.BV - bv) / COLOUR_SCALE, (summary.logRhk - logrhk) / ACTIVITY_SCALE)
    return summary.assign(distance=distance).nsmallest(n, "distance").drop(columns="distance")


def well_sampled_stars(series: pd.DataFrame, min_obs: int = 45) -> list[str]:
    """Stars with at least `min_obs` observations since 2005: the survey's own cut (285 stars)."""
    counts = series[series.BJD >= JD_2005].groupby("Name").size()
    return sorted(counts[counts >= min_obs].index)


# ---------------------------------------------------------------- TESS-Keck Survey release

RV_LAYOUT = {
    "TKS": (0, 12, parse_text),
    "BJD": (46, 62, parse_number),
    "RV": (63, 86, parse_number),
    "eRV": (87, 106, parse_number),
    "SHK": (107, 123, parse_number),
    "Inst": (131, 136, parse_text),
}

# Positions of the columns used from the survey's fitted table (pipe-separated, J/ApJS/272/32 table6).
# A row with no planet letter describes the whole system (its long-term trends).
TABLE6_COLUMNS = {
    "toi": 0,
    "letter": 1,
    "tks": 2,
    "period": 3,
    "t0": 5,
    "K": 7,
    "K_err": 8,
    "eccentricity": 9,  # "~" when the orbit was fitted as circular
    "linear_trend": 16,
    "curved_trend": 19,
}


def load_rvs() -> pd.DataFrame:
    """All 9,204 TESS-Keck Survey measurements, 9,000 of them with a velocity.

    Columns: TKS, BJD, RV, eRV, SHK, Inst. Rows with no velocity (an activity value only) are dropped.
    """
    rows = [read_fixed_width(line, RV_LAYOUT) for line in _lines("J/ApJS/272/32/tksxxrvs.dat")]
    return pd.DataFrame([row for row in rows if not np.isnan(row["RV"])])


def _table6() -> list[dict]:
    """The rows of the survey's fitted table, each cell stripped, keyed by TABLE6_COLUMNS."""
    rows = []
    for line in _lines("J/ApJS/272/32/table6.dat"):
        cells = line.split("|")
        row = {}
        for name, position in TABLE6_COLUMNS.items():
            row[name] = ""
            if position < len(cells):  # a short line leaves the last cells out
                row[name] = cells[position].strip()
        row["toi"] = row["toi"].replace("TOI", "").strip()
        rows.append(row)
    return rows


def _nonzero(cell: str) -> bool:
    value = parse_number(cell)
    return not np.isnan(value) and value != 0


def _has_trend(system_row: dict | None) -> bool:
    """True when the system was fitted with a linear or curved long-term trend."""
    return system_row is not None and (_nonzero(system_row["linear_trend"]) or _nonzero(system_row["curved_trend"]))


def orbit(planet: str) -> dict:
    """The published period and transit time for a planet such as "TOI-669 b".

    Returns only what a fit needs as fixed inputs (TKS star id, P in days, T0 as BJD). The
    published wobble and mass are deliberately not returned: they are the answer key.
    """
    toi, letter = planet.replace("TOI-", "").split()
    for row in _table6():
        if row["toi"] == toi and row["letter"] == letter:
            return {"planet": planet, "TKS": row["tks"], "P": float(row["period"]), "T0": float(row["t0"]) + BTJD}
    msg = f"{planet} is not in the TESS-Keck Survey fitted table."
    raise KeyError(msg)


def _telescope_counts(instruments: pd.Series) -> str:
    """How many velocities each telescope took, such as "HIRES 37 + APF 12"."""
    return " + ".join(f"{name} {count}" for name, count in instruments.value_counts().items())


def single_planet_systems() -> pd.DataFrame:
    """Planets alone in their system, on circular orbits, with no long-term trend.

    The systems you can fit with the simple model in notebook 4, with how many velocities each has.
    Sorted with the clearest signals first. Holds no published wobble or mass.
    """
    rows = _table6()
    system_rows = {row["tks"]: row for row in rows if not row["letter"]}
    planet_rows = [row for row in rows if row["letter"]]
    planets_per_star = Counter(row["tks"] for row in planet_rows)
    rvs = load_rvs()
    velocities = rvs.groupby("TKS").size()
    telescopes = rvs.groupby("TKS").Inst.agg(_telescope_counts)
    chosen = []
    for row in planet_rows:
        tks = row["tks"]
        if planets_per_star[tks] != 1 or row["eccentricity"] != "~" or _has_trend(system_rows.get(tks)):
            continue
        wobble, wobble_err = parse_number(row["K"]), parse_number(row["K_err"])
        strength = 0.0
        if wobble_err:
            strength = wobble / wobble_err
        chosen.append({
            "planet": f"TOI-{row['toi']} {row['letter']}",
            "TKS": tks,
            "P_days": float(row["period"]),
            "velocities": int(velocities.get(tks, 0)),
            "telescopes": telescopes.get(tks, ""),
            "_strength": strength,
        })
    df = pd.DataFrame(chosen).sort_values("_strength", ascending=False).drop(columns="_strength")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- NASA Exoplanet Archive


def planets() -> pd.DataFrame:
    """The planets the notebooks let you measure, with what you can know before measuring them.

    One planet per star, on a circular orbit with no long-term trend, from the TESS-Keck Survey
    release, joined with star properties from the NASA Exoplanet Archive (read 2026-10-25; the star's
    TIC number, position and mass and radius uncertainties read 2026-11-25). Holds no published planet
    radius, wobble or mass: those are what you measure.
    """
    return pd.read_csv(PLANETS_CSV)


def _from_planets_csv(planet: str, column: str) -> float:
    """One value for a planet from the package's own table (planets.csv); KeyError if it is not there."""
    table = planets()
    row = table[table.planet == planet]
    if len(row) == 0:
        msg = f"{planet} is not in habtrain's planets.csv either, so there is no {column} for it. Check its name."
        raise KeyError(msg)
    return float(row[column].iloc[0])


def _archive_csv(columns: str, planet: str) -> str:
    """The NASA Exoplanet Archive's answer, as CSV text, for some columns of one planet's row."""
    name = planet.replace("'", "''")  # quote the name the way ADQL quotes strings
    query = f"select {columns} from pscomppars where pl_name='{name}'"  # noqa: S608 - a read-only public archive
    url = ARCHIVE_TAP + urllib.parse.urlencode({"query": query, "format": "csv"})
    # The archive sometimes fails for a few seconds (an error page, a dropped connection), so ask
    # again after a short wait before giving up.
    for wait in (*ARCHIVE_RETRY_WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=ARCHIVE_TIMEOUT_SECONDS) as response:  # noqa: S310 - a fixed https URL
                return response.read().decode()
        except DOWNLOAD_ERRORS:
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError  # unreachable: the last attempt either returns or raises


def _archive_value(planet: str, column: str) -> float:
    """One number for a planet from the archive, or from planets.csv when the archive cannot give it."""
    try:
        lines = _archive_csv(column, planet).strip().splitlines()
    except DOWNLOAD_ERRORS:
        print(f"The NASA Exoplanet Archive did not answer, so {column} for {planet} comes from planets.csv.")
        return _from_planets_csv(planet, column)
    if len(lines) < 2 or not lines[1].strip():  # noqa: PLR2004 - a header line, then the value
        print(f"The NASA Exoplanet Archive has no {column} for {planet}, so it comes from planets.csv.")
        return _from_planets_csv(planet, column)
    return float(lines[1])


def star_radius(planet: str) -> float:
    """The host star's radius in solar radii (NASA Exoplanet Archive; fallback: planets.csv)."""
    return _archive_value(planet, "st_rad")


def transit_duration(planet: str) -> float:
    """How long the planet's transit lasts, in hours (NASA Exoplanet Archive; fallback: planets.csv)."""
    return _archive_value(planet, "pl_trandur")


def star_mass(planet: str) -> float:
    """The host star's mass in solar masses, from the NASA Exoplanet Archive (fallback: planets.csv)."""
    mass = _archive_value(planet, "st_mass")
    if np.isnan(mass):
        msg = f"Neither the NASA Exoplanet Archive nor planets.csv has a star mass for {planet}."
        raise RuntimeError(msg)
    return mass


class Measured(NamedTuple):
    """A published value and its uncertainty, one number for both sides."""

    value: float
    uncertainty: float


def _symmetric(err_plus: float, err_minus: float) -> float:
    """One uncertainty from an upper and a lower one: the average of their sizes."""
    return float((abs(err_plus) + abs(err_minus)) / 2)


def star(planet: str) -> dict:
    """The host star's TIC number, position, and mass and radius with uncertainties (NASA Exoplanet Archive).

    Returns {"tic", "ra", "dec", "mass", "radius"}; mass and radius are Measured, in solar units.
    """
    columns = "tic_id,ra,dec,st_mass,st_masserr1,st_masserr2,st_rad,st_raderr1,st_raderr2"
    try:
        row = pd.read_csv(io.StringIO(_archive_csv(columns, planet))).iloc[0]
    except DOWNLOAD_ERRORS as error:
        table = planets()
        saved = table[table.planet == planet]
        if len(saved) == 0:
            msg = (
                f"Could not reach the NASA Exoplanet Archive for {planet}'s star ({error}). "
                "Wait a minute and run the cell again."
            )
            raise RuntimeError(msg) from None
        print(f"The NASA Exoplanet Archive did not answer, so {planet}'s star comes from planets.csv.")
        row = saved.iloc[0]
    return {
        "tic": int(str(row.tic_id).replace("TIC", "").strip()),
        "ra": float(row.ra),
        "dec": float(row.dec),
        "mass": Measured(float(row.st_mass), _symmetric(row.st_masserr1, row.st_masserr2)),
        "radius": Measured(float(row.st_rad), _symmetric(row.st_raderr1, row.st_raderr2)),
    }
