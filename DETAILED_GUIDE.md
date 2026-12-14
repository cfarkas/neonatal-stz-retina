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

The measurement workflow uses the Git copy of the scripts. The full run
uses the frozen scripts in the release, checking them against the Git copy.
Both use the saved human decisions. The original layer drawing task is
outside the automated build.

## Download and verify

The full workflow requests the Zenodo metadata once, checks the file list,
and downloads any missing archives into `downloads/`. The public API will
serve the record after publication. The separate `--draft` switch is for
authorised owners testing a completed unpublished draft, using a private
credential file outside the repository. Public runs need no credential.
Never commit a token.

For authors with access to the unpublished deposit, set
`ZENODO_TOKEN_FILE` to the path of a private local token file, then run

```bash
python3 reproduce.py --draft --prepare-only
python3 reproduce.py --draft --workers 2 --with-manuscript
```

The downloader checks the draft identifier and file list before requesting
the archives. The credential is used only for authenticated requests to
the Zenodo API. The draft remains unpublished.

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

The full run adds the supplied registry (Table 1) and rebuilds Tables 2–4.
Table 5 in this portable workflow is the input inventory for this paper.
Table 6 is a frozen conflict report from the wider research archive. The
complete laboratory inventory and its historical audits require additional
material outside the deposited paper dataset.

The nine rebuilt CSVs for Tables 2–4 are checked against their reference
versions. In the measurement build these reference supplements can be
consulted in [figures/supplementary_tables](figures/supplementary_tables/).

## Troubleshooting

- If Zenodo reports an unavailable record or an incomplete file list, use
  `--from-tables` while the data release is pending.
- Check `logs/build-*/` for the failed command. The full analysis writes
  more detail in `Paper/.run/figures-*/`.
- A checksum error identifies a specific file. Move that file aside, check
  the available space and rerun with network access. Preserve any research
  data before replacing a working copy.
- If a worker is killed for lack of memory, rerun with `--workers 1`.
- The manuscript export requires the tools in [SETUP.md](SETUP.md).

Run the offline repository tests with `python3 -m unittest discover -s tests -v`.
