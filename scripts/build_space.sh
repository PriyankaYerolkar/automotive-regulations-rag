#!/usr/bin/env bash
# Assemble a ready-to-push Hugging Face Space folder at build/space/.
# The Space is flat: app.py, the regcite package and requirements.txt sit side by side,
# so `import regcite` works with no install step and no sys.path edits.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build/space"

rm -rf "$OUT"
mkdir -p "$OUT/data"

cp "$ROOT/app.py" "$OUT/app.py"
cp -r "$ROOT/src/regcite" "$OUT/regcite"
find "$OUT/regcite" -name "__pycache__" -type d -prune -exec rm -rf {} +
cp "$ROOT/space/README.md" "$OUT/README.md"
cp "$ROOT/space/requirements.txt" "$OUT/requirements.txt"

if [ -d "$ROOT/data/chroma" ]; then
  cp -r "$ROOT/data/chroma" "$OUT/data/chroma"
else
  echo "WARNING: data/chroma not found. Run 'make index' first, or the Space has no index." >&2
fi

echo "Space folder ready: $OUT"
