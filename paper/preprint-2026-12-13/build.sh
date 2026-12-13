#!/bin/sh
# Build outside the repository: sh build.sh <empty output directory>.  Needs pdflatex and bibtex on PATH.
set -e
here=$(cd "$(dirname "$0")" && pwd); out=$1; mkdir -p "$out"; cp -r "$here"/*.tex "$here"/references.bib "$here"/figures "$out"/; cd "$out"
pdflatex -interaction=nonstopmode main >/dev/null || true; bibtex main >bib.txt || true
pdflatex -interaction=nonstopmode main >/dev/null || true; pdflatex -interaction=nonstopmode main >/dev/null || true
grep -E "^!|undefined|Overfull .hbox \(([2-9][0-9]|[0-9]{3,})" main.log | sort | uniq -c | head -40; grep -i warning bib.txt | head; grep "Output written" main.log
