#!/usr/bin/env bash
# Rebuild the editable manuscript and its PDF using the study's reference styles.
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 check_results.py
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
output=Manuscript_BiolRes
pandoc --from=markdown+pipe_tables --reference-doc=reference.docx \
    manuscript_biolres.md -o "$work/$output.docx"
python3 format_manuscript.py "$work/$output.docx"
libreoffice -env:UserInstallation="file://$work/office" --headless \
    --convert-to pdf --outdir "$work" "$work/$output.docx"
test -s "$work/$output.pdf"
python3 package.py "$work"
mv "$work/$output.docx" "$work/$output.pdf" "$work/Additional file 1.pdf" "$work/Biological_Research.zip" "$work/Retina_complete.pdf" .
