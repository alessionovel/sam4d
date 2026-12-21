# blender -b -P prep_car.py -- <in.glb> <out.blend> <length_axis x|y> <nose_sign +1|-1> <length_m> [drop_prefix,...]
# Output: one object "car", nose along +X, left along +Y, up +Z, wheels on z=0, box centre at x=y=0.
import bpy, sys, math, mathutils
a = sys.argv[sys.argv.index('--') + 1:]
src, dst, axis, sign, L = a[0], a[1], a[2], int(a[3]), float(a[4])
drop = a[5].split(',') if len(a) > 5 and a[5] else []
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
for o in list(bpy.context.scene.objects):
    if o.type != 'MESH' or any(o.name.startswith(d) for d in drop):
        if o.type == 'MESH': bpy.data.objects.remove(o)
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
for o in meshes:  # bake world transforms into the mesh data
    o.data = o.data.copy(); o.data.transform(o.matrix_world); o.parent = None; o.matrix_world = mathutils.Matrix()
for o in list(bpy.context.scene.objects):
    if o.type != 'MESH': bpy.data.objects.remove(o)
bpy.ops.object.select_all(action='DESELECT')
for o in meshes: o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.join()
car = bpy.context.view_layer.objects.active; car.name = 'car'; car.data.name = 'car'
if axis == 'pca':   # scans that are not axis-aligned: main horizontal axis of the vertices -> x
    import numpy as np
    xy = np.array([(p.co.x, p.co.y) for p in car.data.vertices]); xy -= xy.mean(0)
    ev = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    yaw = -math.atan2(ev[1], ev[0]) + (0 if sign > 0 else math.pi)
else:
    yaw = {('x', 1): 0, ('x', -1): math.pi, ('y', 1): -math.pi / 2, ('y', -1): math.pi / 2}[(axis, sign)]
car.data.transform(mathutils.Matrix.Rotation(yaw, 4, 'Z'))
v = [car.matrix_world @ p.co for p in car.data.vertices]
lo = mathutils.Vector([min(p[i] for p in v) for i in range(3)]); hi = mathutils.Vector([max(p[i] for p in v) for i in range(3)])
s = L / (hi.x - lo.x)
car.data.transform(mathutils.Matrix.Scale(s, 4) @ mathutils.Matrix.Translation(-mathutils.Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))))
size = (hi - lo) * s
print('PREP', dst, 'LWH', [round(x, 3) for x in size], 'faces', len(car.data.polygons))
bpy.ops.wm.save_as_mainfile(filepath=dst)
