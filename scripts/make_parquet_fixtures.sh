#!/bin/sh
# Writes the small pyarrow Parquet fixtures under rust/engine/testdata/parquet/.
# Needs pyarrow; run inside a venv: python3 scripts/make_parquet_fixtures.py is the same code
# in Python form if a venv is available. This shell form creates one when missing.
set -eu
cd "$(dirname "$0")/.."
V=.parquet-venv
if [ ! -x "$V/bin/python" ]; then
  python3 -m venv --without-pip "$V"
  curl -sS https://bootstrap.pypa.io/get-pip.py -o .get-pip.py
  "$V/bin/python" .get-pip.py -q
  "$V/bin/pip" install -q --disable-pip-version-check pyarrow
fi
"$V/bin/python" scripts/make_parquet_fixtures.py
