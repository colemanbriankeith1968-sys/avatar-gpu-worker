#!/usr/bin/env bash
# Download Ditto weights into MODEL_CACHE if they are not already on the volume.
set -euo pipefail
python - <<'PY'
import sys
sys.path.insert(0, "/app/src")
import models
path, source, ms = models.ensure_ditto()
print(f"ditto weights at {path} source={source} ms={ms}")
PY
