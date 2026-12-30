#!/usr/bin/env bash
# Esegue l'intera pipeline: generazione dati + analisi. Poi avviare la dashboard.
set -e
cd "$(dirname "$0")"
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
$PY src/genera_dati.py "$@"
$PY src/clustering.py
echo
echo "Fatto. Per aprire la dashboard: streamlit run app.py"
