"""Downloads the scene's assets into blender/assets/ (not versioned):
  cars      3 CC-BY models from Objaverse (Sketchfab authors credited in blender/README.md)
  tex/      CC0 textures from Poly Haven (diffuse + roughness, 2k)
  hdri/     CC0 sky from Poly Haven (4k)
   python fetch_assets.py          (any environment with the objaverse package: pip install objaverse)"""
import json, os, shutil, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'assets')
UA = {'User-Agent': 'sam4d-blender-scene/1.0'}
CARS = {'toyota_pickup': 'cad83751a295463bbb8b823c11a181ea',   # "Toyota Pickup truck" by alban, CC-BY 4.0
        'crown_vic': '9f30d360cee343efb5a441978ddb57bd',       # "2001 Crown Victoria Police Interceptor Game Prop" by haoliu95, CC-BY 4.0
        'smart': '25c6874d173a4f6ca63e150bbd505686'}           # "Smart ForTwo w451 Low poly model" by DanielZhabotinsky, CC-BY 4.0
TEXTURES = ['asphalt_02', 'large_grey_tiles', 'red_brick_03', 'painted_plaster_wall', 'beige_wall_001', 'concrete_wall_003',
            'plastered_wall']
HDRI = 'kloofendal_48d_partly_cloudy_puresky'


def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300).read()


for d in ('cars', 'tex', 'hdri'):
    os.makedirs(os.path.join(A, d), exist_ok=True)
import objaverse
paths = objaverse.load_objects(list(CARS.values()))
for name, uid in CARS.items():
    shutil.copy(paths[uid], os.path.join(A, 'cars', name + '.glb')); print('car', name)
for t in TEXTURES:
    f = json.loads(get(f'https://api.polyhaven.com/files/{t}'))
    for m, key in (('diff', 'Diffuse'), ('rough', 'Rough')):
        open(os.path.join(A, 'tex', f'{t}_{m}.jpg'), 'wb').write(get(f[key]['2k']['jpg']['url']))
    print('texture', t)
f = json.loads(get(f'https://api.polyhaven.com/files/{HDRI}'))
open(os.path.join(A, 'hdri', 'sky.hdr'), 'wb').write(get(f['hdri']['4k']['hdr']['url'])); print('sky', HDRI)
