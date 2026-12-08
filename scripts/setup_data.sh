#!/usr/bin/env bash
# Fetch the benchmark and the ACL repo into data/.
set -euo pipefail
mkdir -p data
[ -d data/BIPIA ] || git clone --depth 1 https://github.com/microsoft/BIPIA.git data/BIPIA
[ -d data/Prompt_Injection_ACL26 ] || git clone --depth 1 https://github.com/preetb1199/Prompt_Injection_ACL26.git data/Prompt_Injection_ACL26
echo "Data ready: data/BIPIA/benchmark and data/Prompt_Injection_ACL26/DATA"
