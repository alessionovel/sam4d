# Final renders.  blender -b scene.blend -P render.py -- <camA|camB> <rgb|masks> <out_dir> [first last [step]]
#  rgb   : EEVEE, 64 samples (default), or Cycles with ENGINE=CYCLES SAMPLES=96 (this Blender build has no denoiser); PNG 1920x1080
#  masks : Workbench, flat colours, no antialiasing: car k -> RGB (k*60, 0, 0) on black (everything else hidden)
import bpy, sys, os
a = sys.argv[sys.argv.index('--') + 1:]
cam, mode, out = a[0], a[1], a[2]
f0, f1 = (int(a[3]), int(a[4])) if len(a) > 4 else (0, bpy.context.scene.frame_end)
step = int(a[5]) if len(a) > 5 else 1
sc = bpy.context.scene; sc.camera = bpy.data.objects[cam]
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGB'
if mode == 'rgb' and os.environ.get('ENGINE', 'EEVEE') == 'EEVEE':   # fast and noise-free (this Blender build has no denoiser)
    sc.render.engine = 'BLENDER_EEVEE'
    e = sc.eevee; e.taa_render_samples = int(os.environ.get('SAMPLES', 64))
    for k, v in (('use_shadows', True), ('use_raytracing', True), ('shadow_ray_count', 2), ('shadow_step_count', 8)):
        if hasattr(e, k): setattr(e, k, v)
elif mode == 'rgb':
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dev in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = dev; prefs.get_devices()
            if any(d.type == dev for d in prefs.devices): break
        except TypeError: pass
    for d in prefs.devices: d.use = d.type != 'CPU'
    sc.cycles.device = 'GPU'
    sc.cycles.samples = int(os.environ.get("SAMPLES", 96)); sc.cycles.use_adaptive_sampling = True; sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.render.film_transparent = False
    print('DEVICE', prefs.compute_device_type, [d.name for d in prefs.devices if d.use])
else:
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.render_aa = 'OFF'
    sh = sc.display.shading; sh.light = 'FLAT'; sh.color_type = 'OBJECT'
    sh.show_shadows = False; sh.show_cavity = False; sh.show_object_outline = False; sh.show_specular_highlight = False
    sc.world = None
    for o in sc.objects:
        if o.type == 'MESH' and o.users_collection[0].name != 'cars': o.hide_render = True
        elif o.type == 'MESH': o.color = (o.pass_index * 60 / 255, 0, 0, 1)
    sh.background_type = 'VIEWPORT'; sh.background_color = (0, 0, 0)
    sc.view_settings.view_transform = 'Standard'
for f in range(f0, f1 + 1, step):
    sc.frame_set(f); sc.render.filepath = f'{out}/{f:06d}.png'
    bpy.ops.render.render(write_still=True)
