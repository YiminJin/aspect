#!/usr/bin/env bash
# In the respective plugin directory. First load interval only.
set -eu
sed -e 's|Output directory = output-stationary-cuts|Output directory = inspect|' \
    -e 's|End time = 0.0126953125|End time = 0.0009765625|' \
    -e 's|List of postprocessors =$|List of postprocessors = phase field fault history|' \
    stationary.prm > inspect.prm
"$1" --validate inspect.prm > inspect-validate.log
"$1" inspect.prm > inspect.log
find inspect -name '*.csv'
