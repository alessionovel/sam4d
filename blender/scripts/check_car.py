# Renders the prepared car from the front (+X), the left (+Y) and above, to check the nose direction and scale.
import bpy, sys, math, mathutils
a = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=a[0]); sc = bpy.context.scene
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.8, 0.8, 0.85, 1)
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sun.data.energy = 3; sun.rotation_euler = (0.6, 0.2, 0.5); sc.collection.objects.link(sun)
sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x, sc.render.resolution_y = 400, 300
for name, loc in [('front', (9, 0, 1.2)), ('left', (0, 9, 1.2)), ('top', (0.01, 0, 12))]:
    cam.location = loc; cam.rotation_euler = (mathutils.Vector((0, 0, 0.7)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = a[1] + '_' + name + '.png'; bpy.ops.render.render(write_still=True)
