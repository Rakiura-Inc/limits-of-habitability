# Limits of Habitability notebooks

Notebooks for the Limits of Habitability lab on [Rakiura](https://labs.rakiura.co). Each runs in Google Colab
with no setup: open it, run the first cell, and it installs what it needs.

## The bootcamp

| Notebook | What you do | Open |
|---|---|---|
| [01_find_your_test_planet](notebooks/01_find_your_test_planet.ipynb) | Find a real planet that could test the lab's size limit, then work out whether it can be weighed | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/01_find_your_test_planet.ipynb) |
| [02_planet_or_star](notebooks/02_planet_or_star.ipynb) | Find a star's magnetic activity cycle in twenty years of data, and decide what it means for a planet search | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/02_planet_or_star.ipynb) |
| [03_find_the_dip](notebooks/03_find_the_dip.ipynb) | Measure a planet's size from the dip in its star's TESS light curve | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/03_find_the_dip.ipynb) |
| [04_weigh_a_planet](notebooks/04_weigh_a_planet.ipynb) | Fit an orbit to radial velocities, weigh a real planet, and decide whether it is rock or gas | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/04_weigh_a_planet.ipynb) |

## TESS-Keck Survey Data Validation (research project)

| Notebook | What you do | Open |
|---|---|---|
| [tess_01_vet_a_candidate](notebooks/tess_01_vet_a_candidate.ipynb) | Read NASA's validation tests for a TESS-Keck Survey planet, check for nearby stars, and fill in a vetting sheet | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/tess_01_vet_a_candidate.ipynb) |
| [tess_02_radius_and_mass](notebooks/tess_02_radius_and_mass.ipynb) | Fit a planet's TESS transits and Keck velocities together for its radius and mass, then test what the answer depends on | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/tess_02_radius_and_mass.ipynb) |

## Joint Fitting of Gaia and Radial Velocity Data (research project)

| Notebook | What you do | Open |
|---|---|---|
| [gaia_01_first_orbitize_fit](notebooks/gaia_01_first_orbitize_fit.ipynb) | Install orbitize!, run its Hipparcos and Gaia example, run it longer, and decide whether it has settled | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/gaia_01_first_orbitize_fit.ipynb) |
| [gaia_02_who_feels_a_pull](notebooks/gaia_02_who_feels_a_pull.ipynb) | Read the Hipparcos-Gaia Catalog of Accelerations for stars from the lab's papers, and decide which feel a pull | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/gaia_02_who_feels_a_pull.ipynb) |
| [gaia_03_inner_planet_from_velocities](notebooks/gaia_03_inner_planet_from_velocities.ipynb) | Recover iota Draconis b's eccentric orbit from public velocities, and check it against the lab's paper | [Colab](https://colab.research.google.com/github/Rakiura-Inc/limits-of-habitability/blob/main/notebooks/gaia_03_inner_planet_from_velocities.ipynb) |

## Data

Everything is public and downloaded by the notebooks when first needed:

- A Catalog of Habitable Zone Exoplanets, Hill et al. 2023, AJ 165, 34: VizieR J/AJ/165/34
- The California Legacy Survey V, Isaacson et al. 2024, ApJS 274, 35: VizieR J/ApJS/274/35
- The TESS-Keck Survey XX, Polanski et al. 2024, ApJS 272, 32: VizieR J/ApJS/272/32
- TESS 2-minute light curves and data validation reports (SPOC) from the Mikulski Archive for Space Telescopes (MAST)
- Star properties from the NASA Exoplanet Archive. `habtrain/planets.csv` holds a small copy, read on 2026-10-25
- Gaia DR3 positions and RUWE, from the ESA Gaia archive; follow-up listings on ExoFOP
- The Hipparcos-Gaia Catalog of Accelerations, EDR3 edition, Brandt 2021, ApJS 254, 42: the paper's FITS supplement
  at the journal, or the same file from the author's page, checked against the checksum in `habtrain/orbits.py`
- iota Draconis velocities: Butler et al. 2006, ApJ 646, 505 (VizieR J/ApJ/646/505) and Hill et al. 2021, AJ 162, 211 (VizieR J/AJ/162/211)

Each VizieR file has two sources. Most come from the paper's machine-readable table at the journal first, then
from CDS; the TESS-Keck Survey files come from CDS first, then from the VizieR mirror at Harvard. A copy is used
only if it matches the checksum recorded in `habtrain/archive_files.csv` (table6 from Harvard, which VizieR
reprints in its own number format, has its own checksum in `habtrain/data.py`). CI downloads every file from its
second source and runs the notebooks on those copies, so a source that goes away shows up in CI first.

### Acknowledgements

This work has made use of the NASA Exoplanet Archive, which is operated by the California Institute of
Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet
Exploration Program. It includes data collected by the TESS mission, obtained from the MAST data archive at
the Space Telescope Science Institute (STScI); funding for the TESS mission is provided by the NASA Explorer
Program. It has made use of the VizieR catalogue access tool, CDS, Strasbourg, France. It has made use of
data from the European Space Agency (ESA) mission Gaia, processed by the Gaia Data Processing and Analysis
Consortium (DPAC). It has made use of the Exoplanet Follow-up Observation Program (ExoFOP) website, which is
operated by the California Institute of Technology, under contract with NASA. Cite the papers above if you
use the data.

## Running it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.11 to 3.15 work; Colab runs 3.12.

```
make local   # install everything into .venv with uv, then open Jupyter Lab on the notebooks
make test    # the tests (pytest, in parallel and in random order)
make lint    # every git hook: ruff on the code and the notebooks, nbstripout, and the rest
make data    # download the archive files into notebooks/data/ and check their checksums
make run     # run every notebook with blank answers into notebooks/executed/
```

tess_02's joint fits run 3,000 steps by default, a few minutes each in Colab; an optional cell carries the
worked example on to the full 20,000. Every random step is seeded (emcee, orbitize!, the random picks), so a
run gives the same numbers every time. CI runs the notebooks exactly as a member does.

`habtrain/` holds the plumbing: downloads and checksums, running emcee once notebook 4 has shown how, the
fiddly plots, recording answers and the Rakiura connection. The notebooks hold the method and the thinking:
the models, the likelihoods and the library calls they teach (lightkurve, astropy, emcee, batman, orbitize!).

### Why habtrain is a package

Each notebook's first cell installs it with
`pip install "habtrain @ git+https://github.com/Rakiura-Inc/limits-of-habitability@main"`, so Colab gets the
code without cloning this repository. That install needs a build system, so `pyproject.toml` builds the package
with hatchling. The TESS project notebooks install `habtrain[tess]`, which adds batman, astroquery and setuptools
(batman still imports distutils); the Gaia project notebooks install `habtrain[orbits]`, which adds orbitize!.
Answers to the exercises are not in this repository: they open on each step in Rakiura after you hand it in.

### Code adapted from community tutorials

Four notebooks follow a community tutorial's steps, and one runs a tutorial's code as written. Each names its
source where it starts, and the licences are in `LICENSES/`:

| Notebook | Follows | Licence |
|---|---|---|
| 03 | lightkurve, "How to recover a known planet" and "Identifying transiting exoplanet signals" | MIT (`LICENSES/lightkurve.txt`) |
| 04 | emcee, "Fitting a model to data"; RadVel, "K2-24 Fitting & MCMC" (the model) | MIT (`LICENSES/emcee.txt`, `LICENSES/radvel.txt`) |
| tess_02 | exoplanet case study, "Fitting TESS data and radial velocities together" (written with batman and emcee) | MIT (`LICENSES/exoplanet-case-studies.txt`) |
| gaia_01 | orbitize!, "Fitting the Hipparcos-Gaia Catalog of Accelerations" (its code, as written) | BSD 3-Clause (`LICENSES/orbitize.txt`) |
| gaia_03 | orbitize!, "Radial Velocity Tutorial for MCMC" | BSD 3-Clause (`LICENSES/orbitize.txt`) |

### Contributing

Install the git hooks with `uvx prek install`; they run on every commit, and CI runs them on every pull request.
Committed notebooks carry no outputs: nbstripout clears them. `scripts/check_cells.py` checks what ruff cannot:
cell length, probing for earlier cells' results, semicolons (see the teaching-code style in the build-lab-bootcamp skill). `uv.lock` pins every dependency for the tests
and CI, and Renovate keeps it and the hooks and actions up to date.

Code: MIT licence (see LICENSE). batman-package, used only by the TESS project notebooks, is GPL-3.0 and is
installed separately, not included here.
