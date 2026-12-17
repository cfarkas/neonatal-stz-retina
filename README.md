# Reproduce the neonatal streptozotocin retina study

We followed fasting glucose, growth and glucose tolerance in C57BL/6 mice.
In six mice we also measured the thickness of five retinal layers and the
distribution of four fluorescent markers.

[Read the draft with all figures](manuscript/Retina_complete.pdf) · [Word](manuscript/Manuscript_BiolRes.docx) · [Browse all 26 panels](FIGURE_GUIDE.md) · [See the data inventory](DATA.md)

**[Download the raw dataset on Zenodo](https://zenodo.org/records/25198163)**
([DOI 10.5281/zenodo.25198163](https://doi.org/10.5281/zenodo.25198163)).
The 31 files are public under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
They include the physiology records, 27 original Leica acquisitions,
reviewed layer maps, analysis code and checksums. No sign-in is required.

Use the included measurements to regenerate the statistics and plots
without downloading the images. To repeat the image measurements as well,
use the [raw-data workflow](#rebuild-from-raw-data).

Both workflows use the illustrated timeline and shared legends below the panels.
They omit two intake dates after the last recorded endpoint in cage 4A
and display the cholesterol results descriptively. See the [figure guide](FIGURE_GUIDE.md).
The standalone Zenodo scripts reproduce the original figures. All recorded
measurements remain in the source tables.

## Rebuild all figures from the included measurements

Use 64-bit Linux with Git, Python 3.10 or newer, and either Python 3.10 with
venv and Poppler or a Conda installation. [Setup instructions](SETUP.md)
cover the environment and optional manuscript tools.

```bash
git clone https://github.com/cfarkas/neonatal-stz-retina.git
cd neonatal-stz-retina
python3 reproduce.py --from-tables --check-only
python3 reproduce.py --from-tables
```

The first run installs pinned scientific packages into a local environment.
The analysis starts from 16 measurement tables. It regenerates the remaining
24 source tables and the manuscript summary, checks 41 CSVs, and validates
the figures and workbook indexes. The six saved projections supply panel 2A.
This mode does not remeasure pixels or repeat manual annotation.

| Figure | Scientific question | Output from this command |
| --- | --- | --- |
| [1](figures/Fig1/Figure_1.pdf) | How did glucose, growth and intake differ across the cohort? | `TableRun/Fig1/` |
| [2](figures/Fig2/Figure_2.pdf) | How did measured thickness and fluorescence vary across retinal layers? | `TableRun/Fig2/` |
| [S1](figures/FigS1/Figure_S1.pdf) | What did terminal assays show in controls and DM2 mice? | `TableRun/FigS1/` |

Each folder contains English and Spanish PDF and PNG figures, separate
English panels, bilingual legends and source CSVs. Workbooks are in
`TableRun/supplementary_tables/`. Add `--with-manuscript` to export the
editable Word manuscript and PDF into `TableRun/manuscript/`. The build
also produces `Biological_Research.zip` with the Word file, two main
figures and [Additional file 1](manuscript/Additional%20file%201.pdf).

## Rebuild from raw data

The [transport manifest](transport_manifest.json) pins all 31 files by size
and SHA-256. Allow about 80 GB free for a 22.34 GB download, 52.37 GB of
extracted inputs, the software environment and outputs. No GPU is required.

Run these commands from the repository root. Completed downloads are checked and reused.

```bash
python3 reproduce.py --check-only
python3 reproduce.py --prepare-only
python3 reproduce.py --workers 2 --with-manuscript
```

With the complete release files already available locally, use
`python3 reproduce.py --archive-dir /path/to/files --workers 2`. The
[advanced guide](DETAILED_GUIDE.md) explains offline runs, verification,
download recovery and how to supply an existing Python environment.

The raw build writes to `Paper/`. It checks the original images, processes
the saved layer maps, recalculates all three figures and exports supplementary
tables. Run logs and the file comparison report are in `logs/build-*/`.

## Verification

A clean build from the release archives matched all 41 reference tables and every figure, panel and legend.
The build from the supplied measurements reproduced all 110 public
figure, panel, legend and source files byte for byte. The public repository
uses a generic reviewer label in one CSV. The numerical data are unchanged.
[GitHub Actions](https://github.com/cfarkas/neonatal-stz-retina/actions/workflows/reproduce.yml)
repeats the measurement-based build.

## What the data support

Twenty of 22 exposed mice and two of 16 controls exceeded 250 mg/dL at
least once. Fifteen exposed mice exceeded the threshold on repeated visits.
The main individual comparisons use 36 animals. Intake uses cages. DM1 and
DM2 refer to study groups defined partly by clinical course and diet.

Only two mice per group contributed to the retinal thickness comparison.
The smallest attainable exact three-group probability is 0.067. Only one
control has a complete GLUT8 profile. The [interpretation notes](DATA.md)
describe differences in imaging settings, the use of both eyes for
threshold estimation and unresolved serum assay checks.

The [complete reading copy](manuscript/Retina_complete.pdf) includes the
manuscript, Figures 1 and 2 and [Additional file 1](manuscript/Additional%20file%201.pdf).
The [editable manuscript](manuscript/Manuscript_BiolRes.docx) is an author review draft.
The authors still need to verify the ethics documentation and complete the
declarations before submission. Run `python3 manuscript/check_results.py` to
check glucose histories, the sensitivity analyses, serum assay discrepancies,
normalised retinal profiles and all six rows of Table 3.

## Cite the dataset

Carrillo-Muñoz MA, Farkas C, Mardones L. Glycaemia, growth and retinal layer
measurements in C57BL/6 mice after neonatal streptozotocin exposure.
Zenodo. 2026. [https://doi.org/10.5281/zenodo.25198163](https://doi.org/10.5281/zenodo.25198163).
