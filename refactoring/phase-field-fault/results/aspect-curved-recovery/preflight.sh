#!/usr/bin/env bash
# Source env.sh first. Nothing writes to the previous experiment.
set -eu
(cd "$h" && sha256sum --quiet --check checksums.sha256 && wc -l checksums.sha256 && sha256sum checksums.sha256)
(cd "$s" && sha256sum --quiet --check checksums.sha256 && wc -l checksums.sha256)
python3 "$h/prepare.py"
(cd "$t" && grep '  lib/' "$h/data/private.sha256" | sha256sum --quiet --check)
