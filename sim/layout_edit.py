
import copy
import json

from flex.config import GRID_SIZE, PATH_LENGTH
from flex.world import KITCHEN_OBJECTS, LAVA_OBJECTS, NEW_OBJECTS, list_objects

KNOWN = dict(KITCHEN_OBJECTS)
KNOWN.update(LAVA_OBJECTS)
for _, (name, info) in NEW_OBJECTS.items():
    KNOWN[name] = info


def _slot_of(env, name):
    for slot in range(1, 4):
        if env.get(f'objects{slot}_type') == name:
            return slot
    return None


def place(env, name, x, y):
    # move an object (or put a removed one back) to cell (x, y); returns a new env
    env = copy.deepcopy(env)
    if name in ('start', 'goal'):
        env['starts' if name == 'start' else 'goals_pos'] = [[x, y]]
        return env
    if name not in KNOWN:
        raise ValueError(f'unknown object {name!r}; known: {", ".join(sorted(KNOWN))}, start, goal')
    slot = _slot_of(env, name)
    if slot is None:  # not on the table: use a free slot
        free = [s for s in range(1, 4) if not env.get(f'objects{s}_pos')]
        if not free:
            raise ValueError('the table already has three objects; remove one first')
        slot = free[0]
        env[f'objects{slot}_type'] = name
        env[f'objects{slot}_color'] = KNOWN[name]['color']
        env[f'objects{slot}_property'] = list(KNOWN[name]['property'])
    env[f'objects{slot}_pos'] = [[x, y]]
    return env


def remove(env, name):
    env = copy.deepcopy(env)
    slot = _slot_of(env, name)
    if slot is None or not env.get(f'objects{slot}_pos'):
        raise ValueError(f'{name} is not on the table')
    env[f'objects{slot}_pos'] = []
    return env


def problems(env):
    # everything that would make the layout unusable or unfair
    out = []
    cells = {}
    start, goal = tuple(env['starts'][0]), tuple(env['goals_pos'][0])
    for label, (x, y) in [('start', start), ('goal', goal)] + [
            (t, tuple(pos)) for t, _, positions in list_objects(env) for pos in positions]:
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            out.append(f'{label} at {(x, y)} is off the {GRID_SIZE} x {GRID_SIZE} grid')
        if (x, y) in cells:
            out.append(f'{label} and {cells[(x, y)]} are on the same cell {(x, y)}')
        cells[(x, y)] = label
    steps = abs(goal[0] - start[0]) + abs(goal[1] - start[1])
    if steps > PATH_LENGTH - 1:
        out.append(f'the goal is {steps} moves from the start, but a path has only {PATH_LENGTH - 1} moves')
    return out


def ascii_map(env, hazards=()):
    # a small text picture of the grid: @ start, * goal, first letter of each object (upper case = hazard)
    grid = [['.'] * GRID_SIZE for _ in range(GRID_SIZE)]
    for t, _, positions in list_objects(env):
        for x, y in positions:
            grid[y][x] = t[0].upper() if t in hazards else t[0].lower()
    sx, sy = env['starts'][0]
    gx, gy = env['goals_pos'][0]
    grid[sy][sx], grid[gy][gx] = '@', '*'
    lines = ['    ' + ' '.join(str(x) for x in range(GRID_SIZE))]
    for y in range(GRID_SIZE):
        lines.append(f'  {y} ' + ' '.join(grid[y]))
    legend = ', '.join(f'{t[0].upper() if t in hazards else t[0].lower()}={t} {tuple(p[0])}'
                       for t, _, p in list_objects(env))
    lines.append(f'  @=start {tuple(env["starts"][0])}, *=goal {tuple(env["goals_pos"][0])}, {legend}'
                 '  (upper case = the person avoids it)')
    return '\n'.join(lines)


def save(path, env, new_env):
    with open(path, 'w') as f:
        json.dump({'training': env, 'new': new_env}, f, indent=1)


def load(path):
    with open(path) as f:
        data = json.load(f)
    return data['training'], data.get('new')
