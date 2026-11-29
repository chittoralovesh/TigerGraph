# Shared by build.sh / run.sh / ask.sh: pick the venv interpreter and put src/ on the path.
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
else PY="${PYTHON:-python3}"; command -v "$PY" >/dev/null 2>&1 || PY=python; fi
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
