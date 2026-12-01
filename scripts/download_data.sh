#!/usr/bin/env bash
# Download PhysioNet/CinC Challenge 2019 training sets A and B (open access, ODC-By).
# Uses the AWS Open Data mirror if the aws CLI exists (fast), else per-file HTTPS from physionet.org.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/raw
mkdir -p "$OUT"
for S in training_setA training_setB; do
  if command -v aws >/dev/null 2>&1; then
    aws s3 sync --no-sign-request --only-show-errors \
      "s3://physionet-open/challenge-2019/1.0.0/training/$S/" "$OUT/$S/"
  else
    mkdir -p "$OUT/$S"
    curl -sL "https://physionet.org/files/challenge-2019/1.0.0/training/$S/" \
      | grep -o 'p[0-9]*\.psv' | sort -u \
      | xargs -P 16 -I{} sh -c '[ -s "'"$OUT/$S"'/{}" ] || curl -sfL -o "'"$OUT/$S"'/{}" "https://physionet.org/files/challenge-2019/1.0.0/training/'"$S"'/{}"'
  fi
  echo "$S: $(ls "$OUT/$S" | wc -l | tr -d ' ') files"
done
