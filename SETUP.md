# Set up the study

The launch script uses Python 3.10 or later. The scientific environment
uses Python 3.10. Both builds use a CPU and run without a display.

## Software

Have Git, Python and the Poppler utility `pdftotext` on your path. On
Ubuntu 22.04, these packages provide Python 3.10 and the required tools.

```bash
sudo apt-get update
sudo apt-get install git python3 python3-venv poppler-utils fonts-liberation
```

The figures use Liberation Sans. If it is unavailable, the renderer uses DejaVu Sans and text widths may change.

On distributions whose default Python is newer, install Python 3.10 with
venv alongside it, or install Conda. If Python 3.10 and Poppler are already
available the launcher uses a venv. Otherwise it can create a local Conda
prefix with both. The launcher installs the [pinned Python packages](analysis/scripts/setup/requirements-lock.txt)
under `.environment/`. A first-time installation needs internet access.

```bash
python3 reproduce.py --from-tables --prepare-only
python3 reproduce.py --from-tables --offline
```

To reuse a prepared Python 3.10 environment instead, pass the path to
`--python`. The launcher checks imports and leaves that environment unchanged.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r analysis/scripts/setup/requirements-lock.txt
.venv/bin/python -m pip check
python3 reproduce.py --from-tables --offline --python .venv/bin/python
```

## Manuscript

The optional text export uses Pandoc, LibreOffice Writer and python-docx
in the Python selected by the shell's `python3`. This is separate from
the scientific environment. For Debian or Ubuntu using the system Python,
install `pandoc`, `libreoffice-writer`, `python3-docx` and `poppler-utils`.

```bash
python3 reproduce.py --from-tables --with-manuscript
```

The editable source is [manuscript_biolres.md](manuscript/manuscript_biolres.md).
The workflow formats this source as DOCX and PDF. It also produces
`Biological_Research.zip` with the editable manuscript, two figure PDFs
and the supplement, plus `Retina_complete.pdf` with all pages in reading
order. The reading copy uses `pdfunite` from Poppler. It recalculates the
reported quantities in [Manuscript_checks.csv](figures/supplementary_tables/Manuscript_checks.csv).
Changing an analysis does not rewrite the scientific prose or the references.

## Resources

Allow several GB of working space for a measurement-based build. For the
complete raw run allow 80 GB including archives, extracted inputs and outputs.
Image processing is memory intensive. The default of one worker is the
most conservative setting. Increase `--workers` only if memory permits.
