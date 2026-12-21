#!/bin/bash
# Puts a sam4d result back into the scene, renders it from both cameras and writes the comparison video.
#   PY=<python of the sam4d environment> bash blender/scripts/run_twin.sh [result, default blender_intersection_mesh_nice_known] [tag]
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}; R=${1:-blender_intersection_mesh_nice_known}; T=${2:-step4}
O=out/blender_intersection; W=out/twin_$T
$PY scripts/export_twin.py $R $W
blender -b scene.blend -P scripts/build_twin.py -- $W scene_twin_$T.blend > logs/twin_$T.log
for c in camA camB; do mkdir -p $W/$c; blender -b scene_twin_$T.blend -P scripts/render.py -- $c rgb $W/$c > logs/twin_${T}_$c.log & done; wait
TWIN_LABEL="twin, $T" $PY scripts/compose.py out/twin_${T}_A_B.mp4 "camera A (input)" $O/rgb $W/camA "camera B (novel view)" $O/camB/rgb $W/camB
$PY scripts/check_twin.py $W
