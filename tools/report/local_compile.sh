#!/usr/bin/env bash
# Test-compile report/ on the Mac with tectonic's offline cache, which lacks a few
# packages and fonts that Overleaf has. Works on a copy in $TMPDIR/rt with those
# packages stripped: citations show [?] and some references show bare numbers there;
# both are fine on Overleaf. Run from the project root; PDF -> $TMPDIR/rt/main.pdf.
set -euo pipefail
RT="${TMPDIR:-/tmp}/rt"
rm -rf "$RT" && mkdir -p "$RT"
cp -r report/main.tex report/sections report/diagrams report/figures report/references.bib "$RT/"
cd "$RT"
python3 - <<'PY'
import re
s = open('main.tex').read()
s = re.sub(r'.*usepackage\{multirow\}.*\n|.*usepackage\[numbers.*\n|.*usepackage\[capitalise.*\n'
           r'|.*fontenc.*\n|.*lmodern.*\n', '', s)
s = s.replace('{plainnat}', '{plain}')
s = s.replace('\\graphicspath{{figures/}}',
              '\\graphicspath{{figures/}}\\providecommand{\\cref}{\\ref}\\providecommand{\\Cref}{\\ref}'
              '\\providecommand{\\citep}{\\cite}\\providecommand{\\citet}{\\cite}')
s = s.replace('\\begin{document}', '\\renewcommand{\\bfseries}{}\\renewcommand{\\textbf}[1]{#1}'
              '\\renewcommand{\\checkmark}{$\\surd$}\n\\begin{document}')
open('main.tex', 'w').write(s)
PY
tectonic -X compile --only-cached --untrusted --keep-logs main.tex > out.txt 2>&1 && echo "OK: $RT/main.pdf" \
  || { grep -E "^!|error:" out.txt | head; exit 1; }
grep -E "Warning|Overfull" main.log | grep -v "Citation\|undefined citations\|There were undefined" | sort -u | head
