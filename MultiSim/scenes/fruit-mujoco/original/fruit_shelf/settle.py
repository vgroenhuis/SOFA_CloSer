"""Drops the fruit into the crates (MuJoCo, all of it free, a few seconds) and writes where it came to rest:
placements.json {'units': [{'product', 'crate', 'row', 'pos', 'quat'}]} (the display's frame, see geometry.py).
A product's units start on a grid in its crate (a layer at a time, turned at random about the vertical) a little
above the floor, and fall.

    <python with mujoco and numpy> settle.py [seconds]"""
import json
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from catalog import PRODUCTS  # noqa: E402
from geometry import crates, crate_boxes, fixtures, product_body, mat_quat, quat_mat  # noqa: E402

v = lambda a: ' '.join(f'{float(x):.6g}' for x in np.ravel(a))


def start_poses(c, body, rng):
    """Where a crate's units start: [(pos, R)] in the world, on a grid over its floor, layer on layer."""
    h = body['half']
    off = body.get('offset', np.zeros(3))
    iw, idp = c['inner']
    round_ = PRODUCTS[c['product']]['shape'] in ('sphere',)
    out = []
    # (the long side across the crate when it fits better that way)
    turn = (iw // (2 * h[1] + 0.004)) * (idp // (2 * h[0] + 0.004)) > (iw // (2 * h[0] + 0.004)) * (idp // (2 * h[1] + 0.004))
    fx, fy = (2 * h[1], 2 * h[0]) if turn else (2 * h[0], 2 * h[1])
    nx, ny = max(1, int(iw // (fx + 0.004))), max(1, int(idp // (fy + 0.004)))
    # (no more layers than there's room for under the top shelf, and two at most)
    room = 0.5
    if c['row'] != 'top':
        for name, group, centre, half, R in fixtures():
            if name == 'top' and abs(c['origin'][1] - centre[1]) < half[1] + c['outer'][1] / 2:
                room = centre[2] - half[2] - c['origin'][2] - 0.01
    layers = max(1, min(2, int(room // (2 * h[2] + 0.012))))
    count = min(c['count'], nx * ny * layers)
    if count < c['count']:
        print(f"  {c['key']} ({c['product']}): room for {count} of {c['count']}")
    k = 0
    layer = 0
    while k < count:
        cells = [(i, j) for j in range(ny) for i in range(nx)]
        if count - k < len(cells):  # (a part-filled layer: spread over the crate, more towards its front, as stocked)
            w = np.array([1.0 / (1.0 + 0.4 * j) for i, j in cells])
            pick = rng.choice(len(cells), count - k, replace=False, p=w / w.sum())
            cells = [cells[c] for c in sorted(pick)]
        for i, j in cells:
            if True:
                x = (i - (nx - 1) / 2) * (iw / nx) + rng.uniform(-0.2, 0.2) * max(iw / nx - fx, 0)
                y = (j - (ny - 1) / 2) * (idp / ny) + rng.uniform(-0.2, 0.2) * max(idp / ny - fy, 0)
                z = h[2] + 0.004 + layer * (2 * h[2] + 0.01) + 0.01 * layer
                yaw = (math.pi / 2 if turn else 0.0) + rng.normal(0, 0.12) + (math.pi if rng.random() < 0.5 else 0)
                Rl = quat_mat([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
                if not round_ and PRODUCTS[c['product']]['shape'] == 'ellipsoid':  # (rolled a bit about its axis)
                    a = rng.uniform(-1, 1)
                    Rl = Rl @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
                local = np.array([x, y, z]) - Rl @ off
                out.append((c['origin'] + c['R'] @ local, c['R'] @ Rl))
                k += 1
        layer += 1
    return out


def main(seconds=3.0):
    rng = np.random.default_rng(3)
    cs = crates()
    world = []
    for c in cs:
        for name, centre, half, R in crate_boxes(c):
            world.append(f'<geom name="{c["key"]}_{name}" type="box" size="{v(half)}" pos="{v(centre)}" '
                         f'quat="{v(mat_quat(R))}"/>')
    for name, group, centre, half, R in fixtures():
        world.append(f'<geom name="fx_{name}" type="box" size="{v(half)}" pos="{v(centre)}" quat="{v(mat_quat(R))}"/>')
    bodies = {}
    units = []
    for c in cs:
        if not c['product'] or not c['count']:
            continue
        b = bodies.setdefault(c['product'], product_body(c['product'], detail=0.3))
        for pos, R in start_poses(c, b, rng):
            name = f'u{len(units)}'
            m = b['mass'] / len(b['geoms'])
            geoms = ''.join(f'<geom type="{t}" size="{v(s)}" pos="{v(p)}" quat="{v(q)}" mass="{m:.6g}"/>'
                            for t, s, p, q in b['geoms'])
            world.append(f'<body name="{name}" pos="{v(pos)}" quat="{v(mat_quat(R))}"><freejoint/>{geoms}</body>')
            units.append({'product': c['product'], 'crate': c['key'], 'row': c['row'], 'name': name})
    xml = f"""<mujoco><option timestep="0.002" cone="elliptic" impratio="5"/>
  <default><geom friction="0.7 0.01 0.015" condim="6" solref="0.004 1"/><joint damping="0.05"/></default>
  <worldbody><geom type="plane" size="20 20 0.1"/>{''.join(world)}</worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    steps = int(seconds / model.opt.timestep)
    stiff = model.geom_solref.copy()
    model.geom_solref[:, 0] = 0.05  # (soft at first: the starting overlaps push apart gently)
    for s in range(steps):
        if s == int(1.0 / model.opt.timestep):
            model.geom_solref[:] = stiff
        mujoco.mj_step(model, data)
        if s % 250 == 0:
            print(f'{s * model.opt.timestep:.1f} s: fastest {np.abs(data.qvel).max():.3f}, contacts {data.ncon}')
    speed = []
    for u in units:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, u['name'])
        dof = model.body_dofadr[bid]
        speed.append((float(np.abs(data.qvel[dof:dof + 6]).max()), u['product'], u['crate']))
    for sp in sorted(speed, reverse=True)[:5]:
        print('  still moving:', sp)
    for u in units:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, u['name'])
        u['pos'] = [round(float(x), 5) for x in data.xpos[bid]]
        u['quat'] = [round(float(x), 6) for x in data.xquat[bid]]
        del u['name']
    # (and whether it stayed in its crate: its centre over the crate's floor, in its frame)
    # (one that rolled into another crate belongs to that one now; one that fell out of all of them is left out)
    def inside(c, p):
        local = c['R'].T @ (np.asarray(p) - c['origin'])
        return abs(local[0]) < c['outer'][0] / 2 and abs(local[1]) < c['outer'][1] / 2 and -0.01 < local[2] < 0.4
    by_key = {c['key']: c for c in cs}
    kept, lost = [], 0
    for u in units:
        if not inside(by_key[u['crate']], u['pos']):
            other = next((c for c in cs if inside(c, u['pos'])), None)
            print(f"  {u['product']} from {u['crate']} rolled {'into ' + other['key'] if other else 'out'}")
            if other is None:
                lost += 1
                continue
            u['crate'], u['row'] = other['key'], other['row']
        kept.append(u)
    units = kept
    json.dump({'about': 'settle.py: the fruit at rest in the crates (metres, the display frame: x along it, y away '
                        'from the aisle, z up; quat w x y z)', 'units': units},
              open(os.path.join(HERE, 'placements.json'), 'w'), indent=0)
    print(f'{len(units)} units, {lost} out of their crate, fastest at the end {np.abs(data.qvel).max():.4f}')


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 3.0)
