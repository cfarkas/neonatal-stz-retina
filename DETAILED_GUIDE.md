# Detailed reproduction guide

## Select a starting point

| Command | What it reads | What it recomputes |
| --- | --- | --- |
| `python3 reproduce.py --from-tables` | Six stored projections and 16 measurement CSVs | Statistics, three bilingual figures, 26 panels, 40 source tables including the 16 inputs, three workbooks and a manuscript summary |
| `python3 reproduce.py` | Verified raw release archives | Image quantification, physiology processing, all figure analyses and the paper supplements |
| `python3 reproduce.py --from-tables --with-manuscript` | The measurement inputs and manuscript Markdown | Measurement-based build plus Word and PDF exports |

Add `--prepare-only` to install the environment and check the inputs before
running the analyses. Add `--check-only` for a local check without installing
or downloading. The two options are mutually exclusive.

Both workflows use this repository’s three stage 02 plotting scripts.
The [Zenodo archive](https://doi.org/10.5281/zenodo.25198163) preserves the
first layout. After validating the download, the raw workflow installs
the current plotting scripts for the illustrated Figure 1A and the shared
legends below the plots. The scripts also apply the intake cutoff and
cholesterol reporting rules described in the [figure guide](FIGURE_GUIDE.md).
On a repeat run, the installer recognises the archived and previous published
plotting scripts by content. It stops before overwriting a locally edited script.
It verifies the deposited measurement and statistical
scripts against the Git copy and stops if they differ. Both builds reuse the
saved human annotations.

## Download and verify

The full workflow checks the public [Zenodo record](https://zenodo.org/records/25198163)
against the local manifest and downloads missing files to `downloads/`.
No token is needed. To regenerate the paper from the original images and
tables on Linux with the [required software](SETUP.md), run

```bash
python3 reproduce.py --check-only
python3 reproduce.py --workers 2 --with-manuscript
```

To use a pre-downloaded release and existing Python environment without
network access, run

```bash
python3 reproduce.py --archive-dir /path/to/files --offline --python /path/to/env/bin/python --prepare-only
python3 reproduce.py --archive-dir /path/to/files --offline --python /path/to/env/bin/python --workers 2 --with-manuscript
```

The archive directory must contain all 31 files. Each downloaded file is
checked against the Git manifest. Partial files are resumed if the server
accepts byte ranges. A server returning a whole file triggers a clean restart
of that download. The workflow verifies all 108 uncompressed paper inputs,
including every LIF, before image analysis. Use a separate clone if you
need a new work directory. The launcher refuses to take over unrelated
`Paper/` or `TableRun/` directories.

## Validation and supplementary materials

Each figure has preparation, analysis and rendering stages numbered 00,
01 and 02. Starting from measurements runs 01 and 02. Validation checks
cohorts, cage membership, exact retinal permutation counts, profile sums,
assay multiplicity, workbook hashes, panels, legends and text in PDF files.
The 41 reference CSVs are compared numerically. Log directories contain
`verification.json`, which also reports how many individual files match
byte for byte. Differences in graphics libraries can affect binary output.

The supplementary tables have their own numbering, separate from the three manuscript tables. The full run adds the supplied registry (Supplementary Table 1) and rebuilds Supplementary Tables 2–4.
Table 5 in this portable workflow is the input inventory for this paper.
Table 6 is a frozen conflict report from the wider research archive. The
complete laboratory inventory and its historical audits require additional
material outside the deposited paper dataset.

The nine rebuilt CSVs for Tables 2–4 are checked against their reference
versions. In the measurement build these reference supplements can be
consulted in [figures/supplementary_tables](figures/supplementary_tables/).

## Troubleshooting

- If Zenodo reports an unavailable record or an incomplete file list, use
  `--from-tables` to continue with the included measurements.
- Check `logs/build-*/` for the failed command. The full analysis writes
  more detail in `Paper/.run/figures-*/`.
- A checksum error identifies a specific file. Move that file aside, check
  the available space and rerun with network access. Preserve any research
  data before replacing a working copy.
- If a worker is killed for lack of memory, rerun with `--workers 1`.
- The manuscript export requires the tools in [SETUP.md](SETUP.md).

Run the offline repository tests with `python3 -m unittest discover -s tests -v`.
