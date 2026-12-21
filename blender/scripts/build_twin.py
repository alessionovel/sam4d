# Puts the reconstructed cars back into the scene in place of the real ones and saves a new .blend to render with
# render.py.   blender -b scene.blend -P build_twin.py -- <twin dir from export_twin.py> <out.blend>
# Each car: the reconstructed surface with its own vertex colours (slightly rough paint), moved to its tracked world
# pose in every frame, and shown only between its first and last reconstructed frame.
import bpy, sys, os, json, mathutils
a = sys.argv[sys.argv.index('--') + 1:]
src, out = a[0], a[1]
spec = json.load(open(os.path.join(src, 'twin.json')))
sc = bpy.context.scene
for o in bpy.data.collections['cars'].objects: o.hide_render = True; o.hide_viewport = True
twin = bpy.data.collections.new('twin'); sc.collection.children.link(twin)
F_END = sc.frame_end
for name, car in spec['cars'].items():
    bpy.ops.wm.ply_import(filepath=os.path.join(src, car['ply']))
    o = bpy.context.selected_objects[0]; o.name = 'twin_' + name
    for c in o.users_collection: c.objects.unlink(o)
    twin.objects.link(o)
    m = bpy.data.materials.new('twin_' + name); m.use_nodes = True
    attr = m.node_tree.nodes.new('ShaderNodeVertexColor'); attr.layer_name = o.data.color_attributes[0].name
    b = m.node_tree.nodes['Principled BSDF']
    m.node_tree.links.new(attr.outputs['Color'], b.inputs['Base Color']); b.inputs['Roughness'].default_value = 0.45
    o.data.materials.append(m)
    for p in o.data.polygons: p.use_smooth = True
    o.rotation_mode = 'QUATERNION'
    frames = {int(k): v for k, v in car['frames'].items()}
    f0, f1 = min(frames), max(frames)
    for f in range(0, F_END + 1):
        show = f0 <= f <= f1
        if show:
            o.matrix_world = mathutils.Matrix(frames[f])
            o.keyframe_insert('location', frame=f); o.keyframe_insert('rotation_quaternion', frame=f)
        o.hide_render = not show; o.keyframe_insert('hide_render', frame=f)
    print('TWIN', name, f0, f1)
bpy.ops.wm.save_as_mainfile(filepath=out)
print('SAVED', out)
