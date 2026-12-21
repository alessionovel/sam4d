import bpy, sys, mathutils
f = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=f)
for o in bpy.context.scene.objects:
    if o.type != 'MESH': print('  ', o.type, o.name); continue
    pts = [o.matrix_world @ mathutils.Vector(c) for c in o.bound_box]
    lo = [round(min(p[i] for p in pts), 2) for i in range(3)]; hi = [round(max(p[i] for p in pts), 2) for i in range(3)]
    print('  MESH', o.name[:30], len(o.data.polygons), lo, hi)
