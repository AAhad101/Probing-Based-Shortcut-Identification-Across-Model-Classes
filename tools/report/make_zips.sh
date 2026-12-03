#!/usr/bin/env bash
# Rebuild report.zip (Overleaf upload) and report_texlyre.zip (TeXlyre project export)
# from report/. Run from the project root. Neither zip is committed.
set -euo pipefail
rm -f report.zip report_texlyre.zip
zip -qr report.zip report -x "report/main.pdf" "*.aux" "*.log" "*.bbl" "*.blg" "*.out" \
  "*.toc" "*.lof" "*.lot" "*.fls" "*.fdb_latexmk" "*.synctex.gz" "*.DS_Store" "*/__pycache__/*"
python3 tools/report/texlyre_zip.py
