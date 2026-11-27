"""The fruit shelf's geometry, shared by settle.py (which drops the fruit into the crates and writes
placements.json) and the scene (FruitMj.py): the crates' poses, the fixtures' boxes, and each product's body (its
collision geoms, mass and drawn meshes, in its own frame).

The display's frame [m]: x along it (0 at its left end, seen from the aisle), y away from the aisle (0 at its
front), z up (0 on the floor)."""
import math
import os

import numpy as np

from catalog import (PRODUCTS, NET_FRUIT, SECTIONS, TOP, TILT_DEG, TOP_TILT_DEG, ROW0_Z, CRATE_H, TOP_CRATE_H,
                     ROW_RISE, TOP_Z, TOP_Y, TOP_DEPTH, WALL)

CM = 0.01
HERE = os.path.dirname(os.path.abspath(__file__))


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def mat_quat(R):
    """A rotation matrix's quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------------------------------------------------------
# The crates and the fixtures
# ---------------------------------------------------------------------------------------------------------------
def crates():
    """Every crate: {'key', 'product', 'count', 'tag', 'row' (0: the front; the top shelf's: 'top'), 'origin' (the
    middle of its floor's top, world), 'R' (its frame: x along the display, y back (up its slope), z up out of its
    floor), 'inner' (width, depth), 'height' (its walls', above the floor)}."""
    out = []
    x = 0.0
    tilt = math.radians(TILT_DEG)
    for width, depth, columns in SECTIONS:
        w, d = width * CM, depth * CM
        for col in columns:
            y_front, z_front = 0.0, ROW0_Z * CM
            for r, (product, count, tag) in enumerate(col):
                R = rot_x(tilt)
                # (the floor's front edge at (y_front, z_front); its middle half a depth up the slope)
                origin = np.array([x + w / 2, y_front, z_front]) + R @ np.array([0.0, d / 2, 0.0])
                out.append({'key': f'c{len(out)}', 'product': product, 'count': count, 'tag': tag, 'row': r,
                            'origin': origin, 'R': R, 'inner': (w - 2 * WALL * CM, d - 2 * WALL * CM),
                            'outer': (w, d), 'height': CRATE_H * CM})
                y_front += d * math.cos(tilt)
                z_front += d * math.sin(tilt) + ROW_RISE * CM
            x += w
    width, depth, items = TOP
    w, d = width * CM, depth * CM
    total = x
    x = (total - w * len(items)) / 2
    tt = math.radians(TOP_TILT_DEG)
    for product, count, tag in items:
        R = rot_x(tt)
        y_front, z_front = TOP_Y * CM + 0.03, TOP_Z * CM + 0.01
        origin = np.array([x + w / 2, y_front, z_front]) + R @ np.array([0.0, d / 2, 0.0])
        out.append({'key': f'c{len(out)}', 'product': product, 'count': count, 'tag': tag, 'row': 'top',
                    'origin': origin, 'R': R, 'inner': (w - 2 * WALL * CM, d - 2 * WALL * CM), 'outer': (w, d),
                    'height': TOP_CRATE_H * CM})
        x += w
    return out


def display_size():
    """(length, depth, height) of the display [m]."""
    cs = crates()
    lo = np.min([c['origin'] - [c['outer'][0] / 2, 0, 0] for c in cs], axis=0)
    hi = np.max([c['origin'] + [c['outer'][0] / 2, 0, 0] for c in cs], axis=0)
    return float(hi[0] - lo[0] + 0.04), float(TOP_Y * CM + TOP_DEPTH * CM + 0.05), float(TOP_Z * CM + 0.3)


def crate_boxes(c):
    """A crate's parts as boxes: [(name, centre (world), half sizes (its frame), R)] -- its floor and four walls."""
    w, d = c['outer']
    h, t, f = c['height'], WALL * CM, 0.012  # (the floor: 12 mm, its top the crate's origin)
    R, o = c['R'], c['origin']
    parts = [('floor', [0, 0, -f / 2], [w / 2, d / 2, f / 2]),
             ('front', [0, -d / 2 + t / 2, h / 2], [w / 2, t / 2, h / 2]),
             ('back', [0, d / 2 - t / 2, h / 2], [w / 2, t / 2, h / 2]),
             ('left', [-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2 - t, h / 2]),
             ('right', [w / 2 - t / 2, 0, h / 2], [t / 2, d / 2 - t, h / 2])]
    return [(n, o + R @ np.array(p, float), np.array(s, float), R) for n, p, s in parts]


def fixtures():
    """The display's frame, as boxes: [(name, group, centre, half sizes, R)]: the plinth (wood, from the floor to
    the front row), the sloped beds the lower crates stand on, the top shelf's plate, its uprights."""
    length, _, _ = display_size()
    cs = crates()
    out = []
    plinth_h = ROW0_Z * CM - 0.04
    lower = [c for c in cs if c['row'] != 'top']
    back = max(float((c['origin'] + c['R'] @ [0, c['outer'][1] / 2, 0])[1]) for c in lower)
    out.append(('plinth', 'plinth', np.array([length / 2, back / 2, plinth_h / 2]),
                np.array([length / 2, back / 2, plinth_h / 2]), np.eye(3)))
    # (each lower crate's bed: a black plate under its floor, down to the plinth)
    for c in lower:
        bottom = c['origin'] + c['R'] @ np.array([0.0, 0.0, -0.012])
        h = max(float(bottom[2]) - plinth_h - 0.01, 0.0)
        if h > 0.01:  # (a block under the crate, its top just under the crate's lowest edge)
            lo_z = plinth_h
            hi_z = float((c['origin'] + c['R'] @ [0, -c['outer'][1] / 2, -0.012])[2]) - 0.001
            yc = float(c['origin'][1])
            out.append((f'bed_{c["key"]}', 'bed', np.array([c['origin'][0], yc, (lo_z + hi_z) / 2]),
                        np.array([c['outer'][0] / 2 - 0.002, c['outer'][1] / 2 * math.cos(math.radians(TILT_DEG)) - 0.004,
                                  (hi_z - lo_z) / 2]), np.eye(3)))
    tz, ty, td = TOP_Z * CM, TOP_Y * CM, TOP_DEPTH * CM
    out.append(('top', 'shelf', np.array([length / 2, ty + td / 2, tz - 0.012]), np.array([length / 2, td / 2, 0.012]),
                np.eye(3)))
    for k in range(5):  # (its uprights, at the back)
        x = 0.02 + k * (length - 0.04) / 4
        out.append((f'post{k}', 'shelf', np.array([x, ty + td - 0.02, (plinth_h + tz) / 2]),
                    np.array([0.015, 0.015, (tz - plinth_h) / 2]), np.eye(3)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# The products
# ---------------------------------------------------------------------------------------------------------------
def _ellipsoid_mesh(radii, n_lat, n_lon):
    """An ellipsoid's points, triangles and uv: the texture projected along y (front and back alike), x across
    it (u) and z up it (v), filling 94% of it (the photo's edge is the fruit's outline)."""
    a, b, c = radii
    pts, uv = [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            x, y, z = math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)
            pts.append([a * x, b * y, c * z])
            uv.append([0.5 + 0.47 * x, 0.5 - 0.47 * z])
    tris = []
    for i in range(n_lat):
        for j in range(n_lon):
            p = i * (n_lon + 1) + j
            q = p + n_lon + 1
            if i > 0:
                tris.append([p, p + 1, q])
            if i < n_lat - 1:
                tris.append([p + 1, q + 1, q])
    return np.array(pts), np.array(tris), np.array(uv)


def _box_mesh(h):
    """A box's six faces (unshared corners): its top's uv the whole image (x across, y up the image), the rest none."""
    x, y, z = h
    faces = {'+z': [[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]], '-z': [[-x, y, -z], [x, y, -z], [x, -y, -z], [-x, -y, -z]],
             '+x': [[x, -y, -z], [x, y, -z], [x, y, z], [x, -y, z]], '-x': [[-x, y, -z], [-x, -y, -z], [-x, -y, z], [-x, y, z]],
             '+y': [[x, y, -z], [-x, y, -z], [-x, y, z], [x, y, z]], '-y': [[-x, -y, -z], [x, -y, -z], [x, -y, z], [-x, -y, z]]}
    top = np.array(faces['+z'], float)
    rest = np.array([p for k, f in faces.items() if k != '+z' for p in f], float)
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    return (top, quad, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)), \
           (rest, np.concatenate([quad + 4 * k for k in range(5)]))


def _net_layout(p):
    """The fruit in a net: their centres (about the net's middle) and radii, packed nx x ny x nz, every other row
    shifted (a heap, not a grid)."""
    radii = np.array(NET_FRUIT[p['fruit']]) * CM / 2
    nx, ny, nz = p['grid']
    pitch = 2 * radii * np.array([0.97, 0.9, 0.85])
    rng = np.random.default_rng(len(p['name']))
    out = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx - (1 if (j + k) % 2 and nx > 2 else 0)):
                shift = 0.5 * pitch[0] if (j + k) % 2 and nx > 2 else 0.0
                out.append([(i - (nx - 1) / 2) * pitch[0] + shift, (j - (ny - 1) / 2) * pitch[1] + 0.25 * k * pitch[1],
                            (k - (nz - 1) / 2) * pitch[2]] + rng.normal(0, 0.003, 3))
    return np.array(out), radii


def product_body(key, detail=1.0):
    """A product's body: {'geoms': [(type, size, pos, quat)] in its frame, 'half' (its box's half sizes), 'mass',
    'parts': [(points, triangles, uv or None, rgba, image name or None)], 'round' (it rolls)}."""
    p = PRODUCTS[key]
    image = f'{key}.jpg'
    tint = TINTS.get(key, [0.8, 0.6, 0.3])
    one = [1.0, 0.0, 0.0, 0.0]
    if p['shape'] in ('sphere', 'ellipsoid'):
        size = np.array(p['size'] * (3 if p['shape'] == 'sphere' else 1), float) * CM / 2
        n_lat, n_lon = max(6, int(10 * detail)), max(8, int(16 * detail))
        pts, tris, uv = _ellipsoid_mesh(size, n_lat, n_lon)
        parts = [(pts, tris, uv, [1, 1, 1, 1], image)]
        if p.get('crown'):  # (a pineapple's leaves, cut short: a dark green cone at its +x end)
            n = 10
            base = [[size[0] * 0.92, 0.035 * math.cos(2 * math.pi * i / n), 0.035 * math.sin(2 * math.pi * i / n)]
                    for i in range(n)]
            cp = np.array(base + [[size[0] + 0.07, 0, 0]])
            ct = np.array([[i, (i + 1) % n, n] for i in range(n)])
            parts.append((cp, ct, None, [0.22, 0.33, 0.16, 1.0], None))
        if p['shape'] == 'sphere':
            geoms = [('sphere', [size[0]], [0, 0, 0], one)]
        else:
            geoms = [('ellipsoid', list(size), [0, 0, 0], one)]
        return {'geoms': geoms, 'half': size, 'mass': p['mass'], 'parts': parts, 'round': True}
    if p['shape'] == 'box':
        h = np.array(p['size'], float) * CM / 2
        (tp, tt, tuv), (rp, rt) = _box_mesh(h)
        parts = [(tp, tt, tuv, [1, 1, 1, 1], image), (rp, rt, None, tint + [1.0], None)]
        return {'geoms': [('box', list(h), [0, 0, 0], one)], 'half': h, 'mass': p['mass'], 'parts': parts,
                'round': False}
    # a net: its fruit (each drawn with the net's photo) and the label hanging off it
    centres, radii = _net_layout(p)
    pts_all, tris_all, uv_all = [], [], []
    n_lat, n_lon = max(5, int(7 * detail)), max(8, int(10 * detail))
    rng = np.random.default_rng(7)
    for c in centres:
        pts, tris, uv = _ellipsoid_mesh(radii, n_lat, n_lon)
        R = quat_mat(_random_yaw(rng))
        tris_all.append(tris + sum(len(q) for q in pts_all))
        pts_all.append(pts @ R.T + c)
        uv_all.append(uv)
    parts = [(np.concatenate(pts_all), np.concatenate(tris_all), np.concatenate(uv_all), [1, 1, 1, 1], image)]
    # (the label: a small white tag lying on top, at one end where the net is tied)
    end = int(np.argmax(centres[:, 0] + 0.5 * centres[:, 2]))
    tx, tz = centres[end, 0], centres[end, 2] + radii[2] + 0.002
    label = np.array([[tx - 0.035, -0.012, tz], [tx + 0.035, -0.012, tz - 0.006], [tx + 0.035, 0.012, tz - 0.006],
                      [tx - 0.035, 0.012, tz]])
    parts.append((label, np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]]), None, [0.95, 0.95, 0.93, 1.0], None))
    r_geom = float(min(radii))
    geoms = [('sphere', [r_geom], list(c), one) for c in centres]
    lo = (centres - radii).min(axis=0)
    hi = (centres + radii).max(axis=0)
    return {'geoms': geoms, 'half': (hi - lo) / 2, 'mass': p['mass'], 'parts': parts, 'round': False,
            'offset': (hi + lo) / 2}


def _random_yaw(rng):
    a = rng.uniform(0, 2 * math.pi)
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


# the plain colour of a box product's sides (its photo's average, roughly)
TINTS = {'passion': [0.75, 0.72, 0.74], 'kiwi_bio_box': [0.1, 0.38, 0.3], 'grapes_red': [0.62, 0.45, 0.5],
         'grapes_crisp': [0.72, 0.8, 0.5], 'kiwi_gold_pack': [0.8, 0.78, 0.7]}
