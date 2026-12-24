#!/bin/sh
# Merge config/default.yaml with the venue file, build missing TensorRT engines, then run.
set -eu
VENUE="${HUD_VENUE_CONFIG:-/config/venue.yaml}"
DATA="${HUD_DATA_DIR:-/data}"
mkdir -p "$DATA"

python - "$VENUE" "$DATA/hud.yaml" <<'PY'
import sys
from pathlib import Path

import yaml

def merge(base, over):
    out = dict(base)
    for key, value in over.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out

venue, target = Path(sys.argv[1]), Path(sys.argv[2])
config = yaml.safe_load(Path("/app/config/default.yaml").read_text(encoding="utf-8")) or {}
if venue.is_file():
    config = merge(config, yaml.safe_load(venue.read_text(encoding="utf-8")) or {})
else:
    print(f"hud-entrypoint: {venue} not found, using defaults", file=sys.stderr)
# Every process reads this one file (HUD_DEFAULT_CONFIG); court_calib.json lands next to it.
target.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
PY
export HUD_DEFAULT_CONFIG="$DATA/hud.yaml"

engine_for() {  # $1 = models.<name>; prints "backend path"
    python -c "import yaml,sys; m=yaml.safe_load(open('$HUD_DEFAULT_CONFIG'))['models']['$1']; print(m['backend'], m['path'])"
}
read -r backend path <<EOF2
$(engine_for shuttle)
EOF2
if [ "$backend" = tensorrt ] && [ ! -f "$path" ]; then
    echo "hud-entrypoint: building $path from ${path%.engine}.onnx (first start, ~1 min)"
    python /app/tools/export_trt.py --onnx "${path%.engine}.onnx" --engine "$path" --fp16
fi
read -r backend path <<EOF2
$(engine_for players)
EOF2
if [ "$backend" = tensorrt ] && [ ! -f "$path" ]; then
    weights="${HUD_PLAYERS_WEIGHTS:-$(dirname "$path")/yolo11s-pose.pt}"
    echo "hud-entrypoint: building $path from $weights (first start, ~2 min)"
    python /app/tools/export_trt.py --yolo "$weights" --yolo-engine "$path" --fp16
fi

exec "$@"
