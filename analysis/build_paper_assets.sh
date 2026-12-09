#!/usr/bin/env bash
# Builds the paper figures and tables from the scored test runs in four_way_results/ and puts them in the
# report folder (the course's ICML template): figures/ (PDF and 600 dpi PNG), tables/ (.tex, .csv, and PNG
# images for slides) and results_preview.pdf, which shows all of them at their final size. No model calls.
# Every scored run is used: later runs of a policy (result folders ending in _r2, _r3, ...) are found by themselves,
# and so is the confidence-threshold baseline scored on each run of the plain agent.
#
#   bash analysis/build_paper_assets.sh <report folder> [calibration_report.md]
#
# Needs python with matplotlib, numpy and pyyaml (PYTHON=... to choose one). The preview and the table images
# also need pdflatex, gs and ImageMagick's convert; without them only figures/ and tables/ are written.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
T=${1:?usage: build_paper_assets.sh <report folder> [calibration_report.md]}
CAL=${2:-}
PY=${PYTHON:-python}
T=$(mkdir -p "$T" && cd "$T" && pwd)
"$PY" "$REPO/analysis/make_paper_assets.py" --repo "$REPO" --outcomes "$REPO/four_way_results" --results "$REPO/four_way_results" \
  --out "$T" --threshold-csv "$REPO/four_way_results/confidence_threshold_final_test_focus/run_outcomes.csv" \
  $(ls "$REPO"/four_way_results/confidence_threshold_final_test_focus_r*/run_outcomes.csv 2> /dev/null | sort -V) \
  ${CAL:+--calibration-report "$CAL"} || exit 1
[ -f "$T/results_preview.tex" ] || cp "$REPO/analysis/results_preview.tex" "$T/results_preview.tex"
command -v pdflatex > /dev/null || { echo "no pdflatex: skipped the preview and the table images"; exit 0; }
[ -f "$T/icml2027.sty" ] || { echo "no icml2027.sty in $T: skipped the preview and the table images"; exit 0; }
B=$(mktemp -d)
cp -r "$T"/. "$B"/ && cd "$B" || exit 1
[ -f tables/tab_calibration_dev.tex ] || sed -i '/tab_calibration_dev/d' results_preview.tex
# The ICML style needs forloop.sty; where TeX does not have it, use a stand-in for this build only.
kpsewhich forloop.sty > /dev/null || cat > forloop.sty <<'STY'
\ProvidesPackage{forloop}[2006/09/18 v3.0 local stand-in for the preview build]
\RequirePackage{ifthen}
\newcommand{\forloop}[5][1]{\setcounter{#2}{#3}\ifthenelse{#4}{#5\addtocounter{#2}{#1}\forloop[#1]{#2}{\value{#2}}{#4}{#5}}{}}
STY
for pass in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error results_preview.tex > build.log 2>&1 || { echo "LaTeX failed:"; grep -E -A3 "^! " build.log | head -20; exit 1; }
done
cp results_preview.pdf "$T"/results_preview.pdf
echo "preview: $(grep -o 'Output written on results_preview.pdf ([0-9]* page' build.log | grep -o '[0-9]*') pages, overfull boxes: $(grep -c 'Overfull' build.log)"
if command -v gs > /dev/null && command -v convert > /dev/null; then
  # Table images for slides: each table without its caption, trimmed, at 300 dpi.
  cat > tables_for_slides.tex <<'TEX'
\documentclass{article}
\usepackage[paperwidth=9in,paperheight=5in,margin=0.3in]{geometry}
\usepackage{times}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath}
\pagestyle{empty}
\renewcommand{\caption}[1]{}
\begin{document}
TEX
  names=$(cd "$T/tables" && ls tab_*.tex | sed 's/\.tex$//')
  for n in $names; do printf '\\input{tables/%s}\\clearpage\n' "$n" >> tables_for_slides.tex; done
  echo '\end{document}' >> tables_for_slides.tex
  if pdflatex -interaction=nonstopmode -halt-on-error tables_for_slides.tex > tables_build.log 2>&1; then
    mkdir -p "$T/tables/png"
    gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r300 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=tpage_%d.png tables_for_slides.pdf
    i=1; for n in $names; do convert tpage_$i.png -strip -trim +repage -bordercolor white -border 30 "$T/tables/png/$n.png" 2> /dev/null; i=$((i+1)); done
    echo "table images for slides: $(ls "$T/tables/png" | wc -l)"
  else echo "table images failed:"; grep -E -A2 "^! " tables_build.log | head -8; fi
fi
rm -rf "$B"
