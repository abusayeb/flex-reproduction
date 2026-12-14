# The grid on a table in PyBullet, with a Franka Panda arm.
# The arm is moved by inverse kinematics only; there is no physics.
import math
import os
import tempfile

import pybullet as p
import pybullet_data
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from flex.config import DISTANCE_CAP, GRID_SIZE

CELL = 0.06         # metres per grid cell
GRID_NEAR = 0.27    # robot base to grid row 0
HAND = 11           # gripper link in panda.urdf
REST = [0.0, -0.35, 0.0, -2.2, 0.0, 1.9, 0.785]

COLORS = {'stove': [0.80, 0.16, 0.15, 1], 'kettle': [0.95, 0.50, 0.10, 1], 'fridge': [0.20, 0.45, 0.80, 1],
          'toaster': [0.62, 0.62, 0.20, 1], 'lava': [0.80, 0.16, 0.15, 1], 'swamp': [0.45, 0.33, 0.20, 1],
          'meadow': [0.25, 0.62, 0.25, 1], 'quicksand': [0.82, 0.72, 0.30, 1]}
RED, GREEN, BLACK, SLATE = [0.80, 0.18, 0.15, 1], [0.10, 0.55, 0.28, 1], [0.12, 0.12, 0.14, 1], [0.25, 0.28, 0.34, 1]

FONT = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold'))
TEXTURES = tempfile.mkdtemp(prefix='flex_labels_')


def on_table(x, y, z=0.0):
    # x across the table, y away from the robot
    return [GRID_NEAR + y * CELL, (x - (GRID_SIZE - 1) / 2) * CELL, z]


class Scene:
    def __init__(self):
        self.client = p.connect(p.GUI)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        self.banner = None

    def is_open(self):
        return p.isConnected(self.client)

    def shape(self, kind, size, pos, rgba):
        # kind: GEOM_BOX (size = half extents), GEOM_CYLINDER (radius, length) or GEOM_SPHERE (radius,)
        if kind == p.GEOM_BOX:
            size = {'halfExtents': size}
        elif kind == p.GEOM_CYLINDER:
            size = {'radius': size[0], 'length': size[1]}
        else:
            size = {'radius': size[0]}
        visual = p.createVisualShape(kind, rgbaColor=rgba, physicsClientId=self.client, **size)
        return p.createMultiBody(0, -1, visual, pos, physicsClientId=self.client)

    def build(self, layout, hazards):
        # layout: {'objects': [(type, x, y)], 'start', 'goal'}; hazards: types to avoid
        c = self.client
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=c)  # draw it all at once
        p.resetSimulation(physicsClientId=c)
        self.banner = None
        self.shape(p.GEOM_BOX, [3, 3, 0.01], [0.4, 0, -0.76], [0.86, 0.87, 0.86, 1])          # floor
        self.shape(p.GEOM_BOX, [0.65, 0.55, 0.375], [0.45, 0, -0.375], [0.80, 0.71, 0.58, 1])  # table
        self.arm = p.loadURDF('franka_panda/panda.urdf', [0, 0, 0], useFixedBase=True, physicsClientId=c)
        for joint, angle in enumerate(REST):
            p.resetJointState(self.arm, joint, angle, physicsClientId=c)
        self.tiles(layout, hazards)
        for kind, x, y in layout['objects']:
            self.add_object(kind, x, y)
        self.labels(layout, hazards)
        middle = (GRID_SIZE - 1) / 2
        p.resetDebugVisualizerCamera(0.85, 0, -66, on_table(middle, middle - 1.6), physicsClientId=c)
        self.move_to(layout['start'])
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=c)

    def tiles(self, layout, hazards):
        # one tile per cell, warmer near things to avoid
        box, middle = p.GEOM_BOX, (GRID_SIZE - 1) / 2
        self.shape(box, [GRID_SIZE * CELL / 2 + 0.006] * 2 + [0.002], on_table(middle, middle, 0.002),
                   [0.55, 0.47, 0.38, 1])
        danger = [(x, y) for kind, x, y in layout['objects'] if kind in hazards]
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                d = min([math.hypot(x - hx, y - hy) for hx, hy in danger] or [DISTANCE_CAP])
                t = 0.9 * max(0.0, 1 - d / DISTANCE_CAP) ** 0.8
                colour = [a * (1 - t) + b * t for a, b in zip([0.93, 0.92, 0.89], [0.98, 0.70, 0.62])] + [1]
                self.shape(box, [CELL / 2 - 0.002, CELL / 2 - 0.002, 0.002], on_table(x, y, 0.005), colour)
        for (x, y), colour in [(layout['start'], BLACK), (layout['goal'], GREEN)]:
            self.shape(box, [CELL / 2 - 0.006, CELL / 2 - 0.006, 0.003], on_table(x, y, 0.008), colour)
        x, y = layout['goal']  # flag on the goal
        self.shape(p.GEOM_CYLINDER, [0.004, 0.10], on_table(x, y, 0.06), [0.9, 0.9, 0.9, 1])
        self.shape(box, [0.002, 0.018, 0.011], on_table(x, y, 0.095), GREEN)

    def add_object(self, kind, x, y):
        box, cylinder, k = p.GEOM_BOX, p.GEOM_CYLINDER, CELL / 0.05  # sizes were made for 5 cm cells
        colour = COLORS.get(kind, SLATE)
        if kind == 'stove':
            self.shape(box, [k * 0.022, k * 0.022, k * 0.015], on_table(x, y, k * 0.022), [0.25, 0.25, 0.27, 1])
            for dx in (-0.2, 0.2):
                for dy in (-0.2, 0.2):
                    self.shape(cylinder, [k * 0.0075, k * 0.003], on_table(x + dx, y + dy, k * 0.038), colour)
        elif kind == 'kettle':
            self.shape(cylinder, [k * 0.017, k * 0.040], on_table(x, y, k * 0.027), colour)
            self.shape(p.GEOM_SPHERE, [k * 0.017], on_table(x, y, k * 0.047), colour)
            self.shape(cylinder, [k * 0.004, k * 0.010], on_table(x, y, k * 0.066), [0.2, 0.2, 0.2, 1])
        elif kind == 'fridge':
            self.shape(box, [k * 0.021, k * 0.021, k * 0.055], on_table(x, y, k * 0.062), [0.92, 0.94, 0.97, 1])
            self.shape(box, [k * 0.022, k * 0.0215, k * 0.003], on_table(x, y, k * 0.070), colour)
        elif kind == 'toaster':
            self.shape(box, [k * 0.018, k * 0.022, k * 0.016], on_table(x, y, k * 0.023), [0.75, 0.75, 0.78, 1])
            self.shape(box, [k * 0.012, k * 0.004, k * 0.002], on_table(x, y, k * 0.040), [0.15, 0.15, 0.15, 1])
            self.shape(box, [k * 0.019, k * 0.023, k * 0.003], on_table(x, y, k * 0.010), colour)
        else:  # LavaLand terrain is a flat patch
            self.shape(box, [k * 0.022, k * 0.022, k * 0.004], on_table(x, y, k * 0.010), colour)

    # ---- text on the table ----
    # debug text can't be placed well, so labels are textured plates

    def plate(self, lines, centre, width, height, background):
        # lines: [(text, rgb)], as large as fits
        w, h = 1024, max(48, int(1024 * height / width))
        image = Image.new('RGB', (w, h), tuple(int(255 * v) for v in background[:3]))
        draw = ImageDraw.Draw(image)
        size = h // len(lines) - 10
        while size > 8 and any(draw.textlength(t, font=ImageFont.truetype(FONT, size)) > w - 16 for t, _ in lines):
            size -= 2
        font = ImageFont.truetype(FONT, size)
        for i, (text, colour) in enumerate(lines):
            draw.text((w / 2, h / len(lines) * (i + 0.5)), text, font=font, anchor='mm',
                      fill=tuple(int(255 * v) for v in colour[:3]))
        file = os.path.join(TEXTURES, f'{len(os.listdir(TEXTURES))}.png')
        image.save(file)
        a, b = width / 2, height / 2
        visual = p.createVisualShape(p.GEOM_MESH, vertices=[[-a, -b, 0], [a, -b, 0], [a, b, 0], [-a, b, 0]],
                                     indices=[0, 1, 2, 0, 2, 3], uvs=[[0, 0], [1, 0], [1, 1], [0, 1]],
                                     normals=[[0, 0, 1]] * 4, physicsClientId=self.client)
        body = p.createMultiBody(0, -1, visual, [centre[0], centre[1], 0.0125], physicsClientId=self.client)
        texture = p.loadTexture(file, physicsClientId=self.client)
        p.changeVisualShape(body, -1, textureUniqueId=texture, rgbaColor=[1, 1, 1, 1], physicsClientId=self.client)
        return body

    def labels(self, layout, hazards):
        # a label by each object, start and goal: in front if free, else right, left or behind
        def rect(cx, cy, w, h):
            return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

        def free(r, taken):
            return not any(r[0] < o[2] and o[0] < r[2] and r[1] < o[3] and o[1] < r[3] for o in taken)

        taken = []
        for kind, x, y in layout['objects']:
            cx, cy, _ = on_table(x, y)
            taken.append(rect(cx, cy, 0.8 * CELL, 0.8 * CELL))
            if kind == 'fridge':  # tall, so it hides the cell behind it
                taken.append(rect(cx, cy + 0.9 * CELL, CELL, CELL))
        items = [(kind + ' (avoid)', (x, y), RED) if kind in hazards else (kind, (x, y), SLATE)
                 for kind, x, y in layout['objects']]
        items += [('start', layout['start'], BLACK), ('goal', layout['goal'], GREEN)]
        for text, (x, y), colour in items:
            w, h = max(1.5, 0.155 * len(text) + 0.45) * CELL, 0.58 * CELL
            ox, oy, _ = on_table(x, y)
            others = [r for r in taken if r != rect(ox, oy, 0.8 * CELL, 0.8 * CELL)]
            gap, spots = 0.42 * CELL, []
            for k in range(4):  # nearest first
                s = k * (h + 0.004)
                spots += [(ox, oy - gap - h / 2 - s), (ox + gap + w / 2 + s, oy),
                          (ox - gap - w / 2 - s, oy), (ox, oy + gap + h / 2 + s)]
            spot = next((s for s in spots if free(rect(*s, w, h), others)), spots[0])
            taken.append(rect(*spot, w, h))
            self.plate([(text, (1, 1, 1))], spot, w, h, colour)

    def say(self, lines):
        # the banner in front of the grid; lines: [(text, rgb)]
        if self.banner is not None:
            p.removeBody(self.banner, physicsClientId=self.client)
        height = 0.62 * CELL * len(lines)
        x, _, _ = on_table(0, (GRID_SIZE - 1) / 2)
        _, y, _ = on_table(-1.6, 0)
        self.banner = self.plate(lines, (x, y - height / 2 + 0.3 * CELL), GRID_SIZE * CELL, height,
                                 (0.97, 0.97, 0.95))

    # ---- the arm ----

    def move_to(self, cell, height=0.15):
        x, y, _ = on_table(*cell)
        angles = p.calculateInverseKinematics(
            self.arm, HAND, [x, y, height], p.getQuaternionFromEuler([math.pi, 0, 0]),
            lowerLimits=[-2.9, -1.76, -2.9, -3.07, -2.9, -0.02, -2.9],
            upperLimits=[2.9, 1.76, 2.9, -0.07, 2.9, 3.75, 2.9],
            jointRanges=[5.8, 3.5, 5.8, 3, 5.8, 3.8, 5.8], restPoses=REST, maxNumIterations=100,
            physicsClientId=self.client)
        for joint in range(7):
            p.resetJointState(self.arm, joint, angles[joint], physicsClientId=self.client)

    def dots(self, points, rgba, radius=0.0085):
        # trail dots, made in one call
        if not points:
            return
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=0.002, rgbaColor=rgba,
                                     physicsClientId=self.client)
        spots = [on_table(x, y, 0.0095) for x, y in points]
        p.createMultiBody(0, -1, visual, batchPositions=spots, physicsClientId=self.client)


def along(path, steps):
    # smooth points between the cells of a path
    points = []
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        for i in range(steps):
            t = i / steps
            t = t * t * (3 - 2 * t)
            points.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    return points + [tuple(path[-1])]
