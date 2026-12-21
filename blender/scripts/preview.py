# Quick EEVEE previews of both cameras at a few frames:  blender -b scene.blend -P preview.py -- <out_dir> f1,f2,...
import bpy, sys
a = sys.argv[sys.argv.index('--') + 1:]
sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_percentage = 50
for cam in ('camA', 'camB'):
    sc.camera = bpy.data.objects[cam]
    for f in map(int, a[1].split(',')):
        sc.frame_set(f); sc.render.filepath = f'{a[0]}/{cam}_{f:03d}.png'; bpy.ops.render.render(write_still=True)
