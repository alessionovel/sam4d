# Builds the city intersection, the three animated cars and the two cameras, and saves scene.blend.
#   blender -b -P scripts/build_scene.py -- <out.blend>
# World frame: metres, z up, ground (asphalt) at z = 0, intersection centre at the origin.
# Roads: N-S along y (x in [-5, 5]) and E-W along x (y in [-5, 5]); right-hand traffic, lanes at +-1.75 m.
import bpy, sys, os, math, random, mathutils
sys.path.insert(0, os.path.dirname(__file__))
from scene_spec import FPS, N_FRAMES, CARS, CAMERAS, car_pose, ROOT, PLAZA

OUT = sys.argv[sys.argv.index('--') + 1]
TEX = os.path.join(ROOT, 'assets', 'tex')
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.frame_start, sc.frame_end = 0, N_FRAMES - 1
sc.unit_settings.system = 'METRIC'


# ---------------------------------------------------------------- materials
def tex_material(name, base, tile_m, rough=None, tint=None):
    """Principled material with a Poly Haven texture set, box-projected in object space (metres)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; N = nt.nodes; Ln = nt.links
    bsdf = N['Principled BSDF']
    tc = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (1 / tile_m,) * 3
    Ln.new(tc.outputs['Object'], mp.inputs['Vector'])
    def img(suffix, noncolor):
        n = N.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(os.path.join(TEX, f'{base}_{suffix}.jpg'), check_existing=True)
        n.projection = 'BOX'; n.projection_blend = 0.25
        if noncolor: n.image.colorspace_settings.name = 'Non-Color'
        Ln.new(mp.outputs['Vector'], n.inputs['Vector']); return n
    d = img('diff', False)
    if tint:
        mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0; mix.inputs['B'].default_value = (*tint, 1)
        Ln.new(d.outputs['Color'], mix.inputs['A']); Ln.new(mix.outputs['Result'], bsdf.inputs['Base Color'])
    else:
        Ln.new(d.outputs['Color'], bsdf.inputs['Base Color'])
    r = img('rough', True)
    if rough is None: Ln.new(r.outputs['Color'], bsdf.inputs['Roughness'])
    else: bsdf.inputs['Roughness'].default_value = rough
    # relief from the texture's own shading (a tangent-space normal map would need UVs, and the boxes have none)
    bump = N.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.15; bump.inputs['Distance'].default_value = 0.02
    Ln.new(d.outputs['Color'], bump.inputs['Height']); Ln.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return m, nt, bsdf


def facade_material(name, base, tile_m, tint=None):
    """Wall texture with a grid of windows (and a shop-window band on the ground floor), computed in the shader
    from the object-space position and normal, so every box becomes a building without extra geometry."""
    m, nt, bsdf = tex_material(name, base, tile_m, tint=tint)
    N = nt.nodes; Ln = nt.links
    glass = N.new('ShaderNodeBsdfPrincipled')
    glass.inputs['Base Color'].default_value = (0.03, 0.04, 0.05, 1); glass.inputs['Roughness'].default_value = 0.06
    glass.inputs['Metallic'].default_value = 0.6
    out = N['Material Output']; mixs = N.new('ShaderNodeMixShader')
    Ln.new(bsdf.outputs['BSDF'], mixs.inputs[1]); Ln.new(glass.outputs['BSDF'], mixs.inputs[2])
    Ln.new(mixs.outputs['Shader'], out.inputs['Surface'])
    tc = N.new('ShaderNodeTexCoord'); geo = N.new('ShaderNodeNewGeometry')
    sp = N.new('ShaderNodeSeparateXYZ'); sn = N.new('ShaderNodeSeparateXYZ')
    Ln.new(tc.outputs['Object'], sp.inputs[0]); Ln.new(geo.outputs['Normal'], sn.inputs[0])
    def op(o, a, b=None, c=None):
        n = N.new('ShaderNodeMath'); n.operation = o
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Ln.new(v, n.inputs[i])
        return n.outputs[0]
    # horizontal coordinate along the wall: x on walls facing +-y, y on walls facing +-x
    u = op('ADD', op('MULTIPLY', sp.outputs['X'], op('ABSOLUTE', sn.outputs['Y'])),
           op('MULTIPLY', sp.outputs['Y'], op('ABSOLUTE', sn.outputs['X'])))
    return m, (N, Ln, op, u, sp, sn, mixs)


def finish_facade(ctx, half_h):
    N, Ln, op, u, sp, sn, mixs = ctx
    z = op('ADD', sp.outputs['Z'], half_h)                                  # height above the pavement
    wall = op('SUBTRACT', 1.0, op('ABSOLUTE', sn.outputs['Z']))             # 0 on roofs
    inband = lambda x, lo, hi: op('MULTIPLY', op('GREATER_THAN', x, lo), op('LESS_THAN', x, hi))
    fu = op('FRACT', op('DIVIDE', u, 3.0)); fz = op('FRACT', op('DIVIDE', z, 3.2))
    win = op('MULTIPLY', op('MULTIPLY', inband(fu, 0.22, 0.78), inband(fz, 0.30, 0.82)), op('GREATER_THAN', z, 4.0))
    shop = op('MULTIPLY', inband(z, 0.6, 3.0), inband(op('FRACT', op('DIVIDE', u, 6.0)), 0.08, 0.92))
    Ln.new(op('MULTIPLY', op('MAXIMUM', win, shop), wall), mixs.inputs['Fac'])


def flat_material(name, rgb, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m


def box(name, center, size, mat, coll):
    me = bpy.data.meshes.new(name)
    hx, hy, hz = (s / 2 for s in size)
    v = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f); me.update()
    o = bpy.data.objects.new(name, me); o.location = center; o.data.materials.append(mat); coll.objects.link(o)
    return o


def plane(name, center, size, mat, coll):
    me = bpy.data.meshes.new(name); hx, hy = size[0] / 2, size[1] / 2
    me.from_pydata([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], [], [(0, 1, 2, 3)]); me.update()
    o = bpy.data.objects.new(name, me); o.location = center; o.data.materials.append(mat); coll.objects.link(o)
    return o


city = bpy.data.collections.new('city'); sc.collection.children.link(city)
cars = bpy.data.collections.new('cars'); sc.collection.children.link(cars)

# ---------------------------------------------------------------- ground, sidewalks, markings
asphalt, *_ = tex_material('asphalt', 'asphalt_02', 4.0)
plane('ground', (0, 0, 0), (400, 400), asphalt, city)
tiles, *_ = tex_material('sidewalk', 'large_grey_tiles', 2.0)
W, SW, CURB = 5.0, 4.5, 0.15            # half road width, sidewalk width, curb height
for sx in (-1, 1):
    for sy in (-1, 1):
        c = (sx * (W + 60), sy * (W + 60), CURB / 2)
        box(f'block_{sx}_{sy}', c, (120, 120, CURB), tiles, city)

paint = flat_material('paint', (0.85, 0.85, 0.82), rough=0.6)
Z = 0.004
for k in range(-30, 31):                 # dashed centre lines outside the crossing
    for axis in ('x', 'y'):
        p = k * 3.0 + 1.5
        if abs(p) < 10: continue
        plane(f'dash_{axis}_{k}', (p, 0, Z) if axis == 'x' else (0, p, Z), (1.6, 0.14) if axis == 'x' else (0.14, 1.6), paint, city)
for s in (-1, 1):                        # crosswalks (zebra) and stop lines on the four arms
    for i in range(9):
        q = -4.0 + i * 1.0
        plane(f'zebra_ns_{s}_{i}', (q, s * 7.0, Z), (0.5, 3.0), paint, city)
        plane(f'zebra_ew_{s}_{i}', (s * 7.0, q, Z), (3.0, 0.5), paint, city)
    plane(f'stop_ns_{s}', (s * 2.5, -s * 9.0, Z), (5.0, 0.4), paint, city)
    plane(f'stop_ew_{s}', (s * 9.0, s * 2.5, Z), (0.4, 5.0), paint, city)

# ---------------------------------------------------------------- buildings
facades = [('red_brick_03', 3.0, None), ('painted_plaster_wall', 3.0, (0.95, 0.85, 0.7)), ('beige_wall_001', 3.0, None),
           ('concrete_wall_003', 4.0, None), ('plastered_wall', 3.0, (0.8, 0.85, 0.95))]
roof = flat_material('roof', (0.25, 0.25, 0.26), rough=0.9)
SET = W + SW + 0.3                       # building line
for sx in (-1, 1):
    for sy in (-1, 1):
        for along in ('x', 'y'):         # one row along each street face of the block
            pos = SET if (sx, sy) != PLAZA else 24.0     # the camera-A corner is an open plaza
            if along == 'y': pos = max(pos, SET + 16.3)  # start past the x row's deepest building: boxes must not overlap
                                                         # (coincident walls render black in Cycles)
            while pos < 75:
                w = random.uniform(9, 16); d = random.uniform(10, 16); h = random.choice([7, 10, 13, 16, 19, 22, 25])
                if along == 'x': c = (sx * (pos + w / 2), sy * (SET + d / 2), CURB + h / 2); size = (w, d, h)
                else:            c = (sx * (SET + d / 2), sy * (pos + w / 2), CURB + h / 2); size = (d, w, h)
                base, tile, tint = random.choice(facades)
                m, ctx = facade_material(f'facade_{sx}_{sy}_{along}_{pos:.0f}', base, tile, tint)
                finish_facade(ctx, h / 2)
                b = box(f'bld_{sx}_{sy}_{along}_{pos:.0f}', c, size, m, city)
                pos += w + random.uniform(0.0, 0.6)

# ---------------------------------------------------------------- street lamps
metal = flat_material('lamp_metal', (0.08, 0.09, 0.1), rough=0.4, metal=0.8)
for sx in (-1, 1):
    for sy in (-1, 1):
        for along in (0, 1):
            px, py = (sx * 14.0, sy * (W + 0.6)) if along == 0 else (sx * (W + 0.6), sy * 14.0)
            box(f'pole_{sx}_{sy}_{along}', (px, py, CURB + 3.5), (0.16, 0.16, 7.0), metal, city)
            ax, ay = (0, -sy * 0.9) if along == 0 else (-sx * 0.9, 0)
            box(f'arm_{sx}_{sy}_{along}', (px + ax, py + ay, CURB + 6.95), (0.1 + abs(ax) * 2, 0.1 + abs(ay) * 2, 0.1), metal, city)

# ---------------------------------------------------------------- sky and sun
w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True
env = w.node_tree.nodes.new('ShaderNodeTexEnvironment')
env.image = bpy.data.images.load(os.path.join(ROOT, 'assets', 'hdri', 'sky.hdr'))
w.node_tree.links.new(env.outputs['Color'], w.node_tree.nodes['Background'].inputs['Color'])
w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.8
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 3.5; sun.data.angle = math.radians(1.5)
sun.rotation_euler = (math.radians(40), 0, math.radians(35)); sc.collection.objects.link(sun)

# ---------------------------------------------------------------- cars (append, then one keyframe per frame)
for car in CARS:
    with bpy.data.libraries.load(os.path.join(ROOT, 'assets', 'prepared', car['asset'] + '.blend')) as (src, dst):
        dst.objects = ['car']
    o = dst.objects[0]; o.name = car['name']; cars.objects.link(o)
    o.pass_index = car['id']
    o.rotation_mode = 'XYZ'              # glTF imports are in quaternion mode, which would ignore rotation_euler
    for f in range(N_FRAMES):
        x, y, yaw = car_pose(car, f / FPS)
        o.location = (x, y, 0.0); o.rotation_euler = (0, 0, yaw)
        o.keyframe_insert('location', frame=f); o.keyframe_insert('rotation_euler', frame=f)

# ---------------------------------------------------------------- cameras
for cam in CAMERAS:
    c = bpy.data.objects.new(cam['name'], bpy.data.cameras.new(cam['name']))
    c.data.sensor_fit = 'HORIZONTAL'; c.data.sensor_width = 36.0
    c.data.lens = 18.0 / math.tan(math.radians(cam['hfov_deg']) / 2)
    c.data.clip_start, c.data.clip_end = 0.1, 1000
    c.location = cam['position']
    c.rotation_euler = (mathutils.Vector(cam['look_at']) - c.location).to_track_quat('-Z', 'Y').to_euler()
    sc.collection.objects.link(c)
sc.camera = bpy.data.objects[CAMERAS[0]['name']]
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
bpy.ops.wm.save_as_mainfile(filepath=OUT)
print('SAVED', OUT)
