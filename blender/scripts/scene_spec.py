"""Everything that defines the scene's motion and cameras (used by build_scene.py and by the ground-truth export)."""
import math, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS, N_FRAMES = 30, 240                  # 8 s
PLAZA = (-1, -1)                         # SW block corner kept free of buildings (camera A stands there)

# Each car's box: L, W, H of the prepared asset (nose +x, wheels on z = 0, box centre at x = y = 0).
CARS = [
    dict(id=1, name='pickup',    asset='toyota_pickup', LWH=(4.700, 1.764, 1.684), route='east'),
    dict(id=2, name='crown_vic', asset='crown_vic', LWH=(5.390, 2.150, 1.651), route='north_left'),
    dict(id=3, name='smart',     asset='smart',     LWH=(2.690, 1.735, 1.503), route='south'),
]


def car_pose(car, t):
    """(x, y, yaw) of the car's box footprint centre at time t [s]; yaw = heading of the nose from +x, CCW."""
    r = car['route']
    if r == 'east':                       # eastbound lane, straight through, 10 m/s
        return -40.0 + 10.0 * t, -1.75, 0.0
    if r == 'south':                      # southbound lane, straight through, 8 m/s, crosses after the others
        return -1.75, 50.0 - 8.0 * t, -math.pi / 2
    if r == 'north_left':                 # northbound, left turn into the westbound lane, 7 m/s
        v, y0, R, cx, cy = 7.0, -20.0, 6.75, -5.0, -5.0
        t1 = (cy - y0) / v; t2 = t1 + R * math.pi / 2 / v
        if t < t1: return 1.75, y0 + v * t, math.pi / 2
        if t < t2:
            th = (t - t1) * v / R
            return cx + R * math.cos(th), cy + R * math.sin(th), th + math.pi / 2
        return cx - v * (t - t2), 1.75, math.pi
    raise ValueError(r)


CAMERAS = [   # A = the input video given to the pipeline; B = the novel view, never seen by the pipeline
    dict(name='camA', position=(-13.0, -13.0, 11.0), look_at=(2.0, 2.0, 0.0), hfov_deg=60.0),
    dict(name='camB', position=(7.5, 24.0, 3.0), look_at=(-1.0, -2.0, 0.6), hfov_deg=60.0),
]
