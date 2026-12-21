# Writes camera.json (camera A, the pipeline's input) and camB/camera.json in the format of sam4d's
# tools/calibrate_from_video.py (world: z up, ground at z = 0; OpenCV camera axes).
#   blender -b scene.blend -P export_cameras.py -- <out_dir>
import bpy, sys, json, math, os
out = sys.argv[sys.argv.index('--') + 1]
sc = bpy.context.scene; W, H = sc.render.resolution_x, sc.render.resolution_y
for name, path in (('camA', 'camera.json'), ('camB', 'camB/camera.json')):
    c = bpy.data.objects[name]
    f = W / 2 / math.tan(c.data.angle_x / 2)
    R = c.matrix_world.to_3x3()
    R_cv = [[R[i][0], -R[i][1], -R[i][2]] for i in range(3)]          # Blender camera (-z forward, y up) -> OpenCV
    d = dict(width=W, height=H, K=[[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], distortion='none (ideal pinhole, Blender render)',
             world=dict(position_m=list(c.matrix_world.translation), R_world_from_cam_opencv=R_cv),
             ground_z=0.0, hfov_deg=math.degrees(c.data.angle_x),
             source=dict(blender_scene='blender_scene/scene.blend', camera=name))
    os.makedirs(os.path.dirname(os.path.join(out, path)) or out, exist_ok=True)
    json.dump(d, open(os.path.join(out, path), 'w'), indent=1); print('CAM', name, round(f, 2), list(c.matrix_world.translation))
