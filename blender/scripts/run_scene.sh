#!/bin/bash
# Builds the Blender intersection and renders the clip with its ground truth, into blender/out/blender_intersection/.
# Needs Blender >= 4.2 (tested 5.0.1) and a Python with numpy + opencv (e.g. the sam4d environment) as $PY.
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
O=out/blender_intersection; mkdir -p $O/rgb $O/masks $O/camB/rgb $O/camB/masks logs
[ -f assets/hdri/sky.hdr ] || $PY scripts/fetch_assets.py
mkdir -p assets/prepared       # car models: nose +x, real length, wheels on z = 0 (axes checked by eye with check_car.py)
blender -b -P scripts/prep_car.py -- assets/cars/toyota_pickup.glb assets/prepared/toyota_pickup.blend pca -1 4.70 > logs/prep.log
blender -b -P scripts/prep_car.py -- assets/cars/crown_vic.glb assets/prepared/crown_vic.blend y -1 5.39 >> logs/prep.log
blender -b -P scripts/prep_car.py -- assets/cars/smart.glb assets/prepared/smart.blend x -1 2.69 >> logs/prep.log
blender -b -P scripts/build_scene.py -- scene.blend > logs/build.log
for c in camA camB; do d=$O; [ $c = camB ] && d=$O/camB
  blender -b scene.blend -P scripts/render.py -- $c masks $d/masks > logs/masks_$c.log
  blender -b scene.blend -P scripts/render.py -- $c rgb $d/rgb > logs/rgb_$c.log
done
blender -b scene.blend -P scripts/export_cameras.py -- $O > logs/cameras.log
$PY scripts/export_gt.py $O
