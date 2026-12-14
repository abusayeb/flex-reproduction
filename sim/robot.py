# Correct the robot arm in words. The LLM edits the features with FLEX, IRL learns the
# weights from the demos, and the arm follows the new plan.
#
#   python main.py robot                             Gen. Only, layout 3, Gemma 4
#   python main.py robot --scenario all --layout 2   another scenario from the paper
#   python main.py robot --demo                      the paper's sentence, then the unseen layout
#   python main.py robot --llm oracle                instant answers
#
# Type "help" in the terminal for the commands.
import argparse
from pathlib import Path
import copy
import dataclasses
import json
import os
import queue
import sys
import threading
import time

# PyBullet prints build info from C; hide it but keep Python's output
sys.stdout.flush()
sys.stderr.flush()
_null = os.open(os.devnull, os.O_WRONLY)
sys.stdout = os.fdopen(os.dup(1), 'w', buffering=1)
sys.stderr = os.fdopen(os.dup(2), 'w', buffering=1)
os.dup2(_null, 1)
os.dup2(_null, 2)

import numpy as np  # noqa: E402
import pybullet as p  # noqa: E402

from flex import irl  # noqa: E402
from flex.config import DELTA, DEMO_SEED_OFFSET, GRID_SIZE, N_DEMOS, OLLAMA_HOST, PATH_LENGTH  # noqa: E402
from flex.editing import MASKS, Context, add, generalize  # noqa: E402
from flex.features import feature_table, goal_feature, property_of  # noqa: E402
from flex.flexv import bic_score  # noqa: E402
from flex.llm import make_llm, post_json  # noqa: E402
from flex.scenarios import all_scenarios, personal_scenarios  # noqa: E402
from flex.world import (KITCHEN_OBJECTS, NEW_OBJECTS, goal_index, index_to_cell,  # noqa: E402
                        list_objects, start_index)
from sim.scene import Scene, along  # noqa: E402

# the paper's seven KitchenWorld scenarios (Table 2), plus two of mine
SCENARIOS = {'add': 'Add Only', 'gen': 'Gen. Only', 'mask': 'Mask Only', 'add+gen': 'Add+Gen.',
             'add+mask': 'Add+Mask', 'mask+gen': 'Mask+Gen.', 'all': 'All Three',
             'kettle': 'Personal/Add Only', 'shortest': 'Add+Gen.'}
SHORTEST_SENTENCE = 'Stay away from hot things like the stove.'  # Gemma 4 generalizes from this one
ORANGE, GREY = [0.92, 0.42, 0.08, 1], [0.55, 0.57, 0.62, 1]
DARK, SOFT, BLUE, AMBER, GREEN, RED = (0.1, 0.1, 0.12), (0.38, 0.4, 0.45), (0.1, 0.3, 0.7), (0.6, 0.35, 0), \
    (0.05, 0.45, 0.2), (0.7, 0.1, 0.1)
OBJECTS = dict(KITCHEN_OBJECTS, toaster=NEW_OBJECTS['kitchen'][1])

HELP = """  Anything else you type is a correction for the robot. Commands:
    new / back               try the unseen layout (with a toaster) / go back to the training layout
    features                 what the robot knows now, with its weights
    demos                    show or hide the person's demonstrations
    reset                    forget all corrections
    map                      the grid as the window shows it (x up, y across, 0 to 8)
    place <object> <x> <y>   move an object, e.g.  place kettle 5 6   (stove, kettle, fridge, toaster)
    remove <object>          take an object off the table
    start <x> <y>, goal <x> <y>
    save <file>, load <file> keep or reload both layouts as JSON
    quit"""


def names(features):
    return ', '.join(f.name.replace('distance_to_', '').replace('_', ' ') for f in features)


def cells(path):
    return [tuple(int(v) for v in index_to_cell(i)) for i in path]


def change(old, new):
    # what one FLEX step did: "+ stove", "stove → heat source", "- fridge" or "no change"
    def short(f):
        return f.name.replace('distance_to_', '').replace('_', ' ')
    before, after = [short(f) for f in old], [short(f) for f in new]
    gone, came = [n for n in before if n not in after], [n for n in after if n not in before]
    if not gone and not came:
        return 'no change'
    if len(gone) == 1 and len(came) == 1:
        return f'{gone[0]} → {came[0]}'
    return '   '.join([f'+ {n}' for n in came] + [f'- {n}' for n in gone])


def rule(title=''):
    return f'── {title} ' + '─' * max(4, 62 - len(title)) if title else '─' * 66


# ---- layouts ----

def slot_of(env, kind):
    return next((s for s in (1, 2, 3) if env.get(f'objects{s}_type') == kind), None)


def place(env, kind, x, y):
    env = copy.deepcopy(env)
    if kind in ('start', 'goal'):
        env['starts' if kind == 'start' else 'goals_pos'] = [[x, y]]
        return env
    if kind not in OBJECTS:
        raise ValueError(f'unknown object "{kind}"; try {", ".join(OBJECTS)}')
    slot = slot_of(env, kind) or next((s for s in (1, 2, 3) if not env.get(f'objects{s}_pos')), None)
    if slot is None:
        raise ValueError('the table already has three objects; remove one first')
    env[f'objects{slot}_type'] = kind
    env[f'objects{slot}_color'] = OBJECTS[kind]['color']
    env[f'objects{slot}_property'] = list(OBJECTS[kind]['property'])
    env[f'objects{slot}_pos'] = [[x, y]]
    return env


def remove(env, kind):
    env = copy.deepcopy(env)
    slot = slot_of(env, kind)
    if slot is None or not env.get(f'objects{slot}_pos'):
        raise ValueError(f'there is no {kind} on the table')
    env[f'objects{slot}_pos'] = []
    return env


def tidy(env):
    # the layout generator can put an object on the start or goal (unseen layout 2: fridge on the goal);
    # the experiments keep it as it is, so the window moves it to the nearest free cell instead
    env = copy.deepcopy(env)
    taken = {tuple(env['starts'][0]), tuple(env['goals_pos'][0])}
    taken |= {tuple(c) for _, _, cs in list_objects(env) for c in cs if tuple(c) not in taken}
    ends = {tuple(env['starts'][0]), tuple(env['goals_pos'][0])}
    for slot in (1, 2, 3):
        cells_here = env.get(f'objects{slot}_pos') or []
        if cells_here and tuple(cells_here[0]) in ends:
            x, y = cells_here[0]
            free = [(abs(a - x) + abs(b - y), a, b) for a in range(GRID_SIZE) for b in range(GRID_SIZE)
                    if (a, b) not in taken]
            _, a, b = min(free)
            env[f'objects{slot}_pos'] = [[a, b]]
            taken.add((a, b))
    return env


def check(env):
    # refuse a layout the planner can't use
    seen = {}
    start, goal = tuple(env['starts'][0]), tuple(env['goals_pos'][0])
    for name, (x, y) in [('start', start), ('goal', goal)] + [(t, tuple(c)) for t, _, cs in list_objects(env) for c in cs]:
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            raise ValueError(f'{name} at ({x}, {y}) is off the grid; x and y go from 0 to {GRID_SIZE - 1}')
        if (x, y) in seen:
            raise ValueError(f'{name} and {seen[(x, y)]} would be on the same cell ({x}, {y})')
        seen[(x, y)] = name
    moves = abs(goal[0] - start[0]) + abs(goal[1] - start[1])
    if moves > PATH_LENGTH - 1:
        raise ValueError(f'the goal is {moves} moves from the start, but a path has only {PATH_LENGTH - 1}')


def text_map(env, hazards):
    # drawn like the window: x up, y across. @ start, * goal, upper case = avoid
    grid = [['.'] * GRID_SIZE for _ in range(GRID_SIZE)]  # grid[x][y]
    for kind, _, positions in list_objects(env):
        for x, y in positions:
            grid[x][y] = kind[0].upper() if kind in hazards else kind[0]
    (sx, sy), (gx, gy) = env['starts'][0], env['goals_pos'][0]
    grid[sx][sy], grid[gx][gy] = '@', '*'
    rows = ['  x']
    rows += [f'  {x}  ' + ' '.join(grid[x]) for x in reversed(range(GRID_SIZE))]
    rows += ['     ' + ' '.join(map(str, range(GRID_SIZE))) + '  y']
    return '\n'.join(rows) + '\n  @ start, * goal, upper case = the person avoids it'


# ---- the robot and the person ----

class Robot:
    def __init__(self, args):
        self.args = args
        pool = personal_scenarios() if args.scenario == 'kettle' else all_scenarios(['kitchen'])
        self.scenario = next(s for s in pool if s.world == 'kitchen' and s.name == SCENARIOS[args.scenario])
        if args.scenario == 'shortest':  # mine: starts with only goal
            self.start, self.sentence = [goal_feature()], SHORTEST_SENTENCE
        else:  # the paper's setup
            self.start, self.sentence = self.scenario.initial_features(), self.scenario.correction
        self.llm = make_llm(args.llm)
        if getattr(args, 'live', False) and not args.llm.startswith('oracle'):
            # live: always ask the model; read no saved reply and save none
            self.llm.cache, self.llm.cache_file = {}, None
        if hasattr(self.llm, 'think_for'):  # Gemma thinks only on some steps
            self.llm.think_for = {'all': None, 'none': set(), 'key-steps': {'generalize', 'mask'}}[args.think]
        self.seed = args.layout
        self.new_env = tidy(self.scenario.new_env(self.seed))
        env = tidy(self.scenario.env(self.seed))
        if args.layout_file:
            with open(args.layout_file) as f:
                saved = json.load(f)
            env, self.new_env = saved['training'], saved.get('new') or self.new_env
        self.features, self.history = list(self.start), []
        self.set_training(env)

    def set_training(self, env):
        # new demos on this layout, then learn again
        check(env)
        self.env = env
        reward = self.scenario.true_reward(env)
        self.demos = irl.sample_demos(reward, start_index(env), goal_index(env), N_DEMOS,
                                      np.random.default_rng(DEMO_SEED_OFFSET + self.seed))
        self.before = self.weights_for(self.start)
        self.weights = self.weights_for(self.features)

    def set_new(self, env):
        check(env)
        self.new_env = env

    def reset(self):
        self.features, self.history = list(self.start), []
        self.weights = self.before

    def weights_for(self, features):
        return irl.learn_weights(feature_table(features, self.env), self.demos,
                                 start_index(self.env), goal_index(self.env))[0]

    def plan(self, env, features=None, weights=None):
        # best path on env and its true score (1.00 is perfect)
        features, weights = features or self.features, self.weights if weights is None else weights
        start, goal = start_index(env), goal_index(env)
        path, _ = irl.best_path(feature_table(features, env) @ weights, start, goal)
        return cells(path), float(irl.normalized_reward(self.scenario.true_reward(env), path, start, goal))

    def hazards(self, env):
        truth = self.scenario.truth
        return {kind for kind, props, _ in list_objects(env) if truth == kind or truth in props}

    def covers(self, env, features=None):
        # tick each object to avoid that a feature covers
        props = {property_of(f, env) for f in (features or self.features)}
        hot = [(kind, set(p)) for kind, p, _ in list_objects(env) if kind in self.hazards(env)]
        line = '   '.join(f'{kind} {"✓" if kind in props or props & p else "✗"}' for kind, p in hot)
        # objects the robot avoids that the person doesn't care about
        extra = [kind for kind, p, _ in list_objects(env) if kind not in self.hazards(env) and (kind in props or props & set(p))]
        return line + (f'   (also avoids {", ".join(extra)}: not needed)' if extra else '')

    def objects_line(self, env):
        hot, other = [], []
        for kind, _, positions in list_objects(env):
            (hot if kind in self.hazards(env) else other).append(f'{kind} {tuple(positions[0])}')
        return f'avoid: {", ".join(hot) or "nothing"}' + (f'    harmless: {", ".join(other)}' if other else '')

    def correct(self, text, ask, log):
        context = Context(self.env, self.llm, dataclasses.replace(self.scenario, correction=text), self.demos,
                          self.args.code)

        def step(name, function, *inputs):
            started = time.time()
            result = function(*inputs)
            log(name, change(inputs[0], result), f'{time.time() - started:.0f} s')
            return result

        added = step('Add', add, self.features, context)
        general = step('Generalize', generalize, added, context)
        if self.args.method == 'flexv':
            general = self.verify(added, general, context, ask, log)
        features = step('Mask', MASKS[self.args.mask], general, context)
        if self.args.method == 'flexv':
            features = self.verify_mask(general, features, context, log)
        self.features, self.weights = features, self.weights_for(features)
        self.history.append(text)

    def verify_mask(self, before, after, context, log):
        # FLEX-V for Mask (window only): put back a removed feature if the demos still need it
        kept = list(after)
        for f in [f for f in before if f.name not in {k.name for k in after}]:
            label = f.name.replace('distance_to_', '').replace('_', ' ')
            without, with_it = float(bic_score(kept, context)), float(bic_score(kept + [f], context))
            if with_it - without >= DELTA:
                log('FLEX-V', f'the demos still keep away from "{label}" ({with_it:.1f} vs {without:.1f}), so keep it')
                kept.append(f)
            else:
                log('FLEX-V', f'the demos don\'t need "{label}", so removing it is right')
        return kept

    def verify(self, specific, general, context, ask, log):
        # FLEX-V, but it asks you when the demos can't decide
        old = {property_of(f, self.env) for f in specific}
        new = {property_of(f, self.env) for f in general}
        if old == new:
            return general
        s, g = float(bic_score(specific, context)), float(bic_score(general, context))
        only = ', '.join(sorted(old - new)).replace('_', ' ')
        every = ', '.join(sorted(new - old)).replace('_', ' ')
        if abs(g - s) >= DELTA:
            better = every if g > s else only
            log('FLEX-V', f'the demos fit "{better}" better ({max(s, g):.1f} vs {min(s, g):.1f}), so keep "{better}"')
            return general if g > s else specific
        log('FLEX-V', f'the demos fit both about the same ({s:.1f} vs {g:.1f}), so ask')
        answer = ask(f'Did you mean only "{only}" (o) or every "{every}" (a)?')
        return general if answer.strip().lower().startswith('a') else specific


# ---- the window ----

class Window:
    def __init__(self, robot):
        self.robot = robot
        self.scene = Scene()
        self.on_new = False
        self.show_demos = False

    def env(self):
        return self.robot.new_env if self.on_new else self.robot.env

    def wait(self, seconds):
        # keep the window alive; False once closed
        end = time.time() + seconds
        while time.time() < end:
            if not self.scene.is_open():
                return False
            p.getConnectionInfo(physicsClientId=self.scene.client)
            time.sleep(0.01)
        return True

    def status(self, note, colour):
        r = self.robot
        said = f'Person said: "{r.history[-1]}"' if r.history else 'No correction yet'
        where = 'NEW layout (unseen toaster)' if self.on_new else 'training layout'
        self.scene.say([(f'Robot knows: {names(r.features)}', DARK), (f'{said}  |  {where}', SOFT), (note, colour)])

    def show(self):
        # grey: path before corrections, orange: path now
        env, r = self.env(), self.robot
        objects = [(kind, x, y) for kind, _, positions in list_objects(env) for x, y in positions]
        self.scene.build({'objects': objects, 'start': tuple(env['starts'][0]), 'goal': tuple(env['goals_pos'][0])},
                         r.hazards(env))
        if self.show_demos and not self.on_new:
            for demo in r.demos:
                self.scene.dots(along(cells(demo), 3), GREY, 0.0035)
        before, before_score = r.plan(env, r.start, r.before)
        path, score = r.plan(env)
        if r.history:
            self.scene.dots(along(before, 6), GREY, 0.0075)
        self.status('Moving...', BLUE)
        for point in along(path, 10):
            self.scene.move_to(point)
            self.scene.dots([point], ORANGE)
            if not self.wait(0.01):
                return score, before_score
        if r.history:
            method = 'FLEX-V' if r.args.method == 'flexv' else 'FLEX'
            self.status(f'Grey = before the correction: {before_score:.2f}     Orange = after {method}: {score:.2f}', GREEN)
        else:
            self.status(f'Before any correction. Score: {score:.2f}', GREEN)
        return score, before_score


def edit_layout(words, robot, window):
    env = window.env()
    command = words[0]
    if command == 'map':
        print(text_map(env, robot.hazards(env)))
        return
    if command == 'save':
        with open(words[1], 'w') as f:
            json.dump({'training': robot.env, 'new': robot.new_env}, f, indent=1)
        print(f'  Saved both layouts to {words[1]}')
        return
    if command == 'load':
        with open(words[1]) as f:
            saved = json.load(f)
        robot.set_training(saved['training'])
        robot.set_new(saved.get('new') or robot.new_env)
    else:
        if command == 'remove':
            env = remove(env, words[1])
        elif command in ('start', 'goal'):
            env = place(env, command, int(words[1]), int(words[2]))
        else:
            env = place(env, words[1], int(words[2]), int(words[3]))
        if window.on_new:
            robot.set_new(env)
        else:
            robot.set_training(env)
    env = window.env()
    score, _ = window.show()
    print('  Layout changed' + ('' if window.on_new else ': new demonstrations, the robot learned again'))
    print(f'  Keeps away   {robot.covers(env)}')
    print(f'  Score        {score:.2f}\n')


def warm_up(llm):
    # load Gemma early so the first answer is faster
    try:
        post_json(f'{OLLAMA_HOST}/api/chat', {'model': llm.model, 'stream': False, 'think': False, 'keep_alive': '30m',
                                             'messages': [{'role': 'user', 'content': 'hi'}]}, {}, tries=1)
    except Exception:
        pass  # the first correction will report it


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python main.py robot', description='Correct the robot arm in words.')
    parser.add_argument('--llm', default='ollama:gemma4:26b', help='ollama:<model>, openai:<model> or oracle')
    parser.add_argument('--method', default='flex', choices=['flex', 'flexv'])
    parser.add_argument('--scenario', default='gen', choices=list(SCENARIOS),
                        help="one of the paper's scenarios (add, gen, mask, add+gen, add+mask, mask+gen, all), "
                             "kettle (the personal preference) or shortest (the robot starts with only goal)")
    parser.add_argument('--layout', type=int, default=3, help='layout seed; 0 to 4 are the ones in the report')
    parser.add_argument('--layout-file', help='start from layouts saved with the save command')
    parser.add_argument('--say', action='append', default=[], metavar='CORRECTION',
                        help='a correction to give by itself at the start (repeat for more)')
    parser.add_argument('--then-new', action='store_true', help='then try the unseen layout')
    parser.add_argument('--demo', action='store_true', help="the scenario's own correction, then the unseen layout")
    parser.add_argument('--code', default='template', choices=['template', 'llm'],
                        help='feature code: the checked distance template for the property the LLM picks (default, '
                             'works on any layout), or code the LLM writes itself, as in the paper')
    parser.add_argument('--live', action='store_true',
                        help='always ask the model now: no saved replies are used or saved')
    parser.add_argument('--mask', default='intent', choices=['intent', 'paper'],
                        help="Mask that judges by the person's intent (default, ours), or the paper's Mask prompt")
    parser.add_argument('--think', default='key-steps', choices=['key-steps', 'all', 'none'],
                        help='when Gemma may think first: Generalize and Mask only (default), every step, or never')
    parser.add_argument('--compare', choices=['flex', 'flexv'],
                        help='the FLEX vs FLEX-V room: flex for "Don\'t burn yourself on the stove.", '
                             'flexv for "Stay away from my kettle."')
    args = parser.parse_args(argv)
    if args.compare:  # same room for both; the robot starts knowing only the goal
        args.layout_file = str(Path(__file__).parent / 'layouts' / 'flex_vs_flexv.json')
        if args.compare == 'flex':  # the person avoids every heat source
            args.llm, args.scenario, args.method = 'oracle', 'shortest', 'flex'
        else:  # the person avoids only their kettle; the model always generalizes, FLEX-V checks it
            args.llm, args.scenario, args.method = 'oracle:overgeneralize', 'kettle', 'flexv'

    try:
        robot = Robot(args)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f'Could not start: {error}')
    if args.compare:
        robot.sentence = "Don't burn yourself on the stove." if args.compare == 'flex' else 'Stay away from my kettle.'
    if hasattr(robot.llm, 'think_for'):
        threading.Thread(target=warm_up, args=(robot.llm,), daemon=True).start()
    window = Window(robot)

    script = args.say + ([robot.sentence] if args.demo and not args.say else [])
    script += ['new'] if args.then_new or args.demo else []
    todo, answers, events = queue.Queue(), queue.Queue(), queue.Queue()
    for line in script:
        todo.put((line, True))
    busy, asking = threading.Event(), threading.Event()

    def read_terminal():
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                todo.put(('quit', False))
                return
            if asking.is_set():
                answers.put(line)
            else:
                if busy.is_set() and line.strip():
                    print('  (noted; I will do that next)')
                todo.put((line, False))

    def ask(question):
        asking.set()
        events.put(('ask', question))
        answer = answers.get()
        asking.clear()
        return answer

    def think(text):
        try:
            robot.correct(text, ask, lambda *info: events.put(('step', *info)))
            events.put(('done',))
        except SystemExit as error:  # Ollama or the model is missing
            events.put(('error', str(error)))
        except Exception as error:
            events.put(('error', f'{type(error).__name__}: {error}'))

    threading.Thread(target=read_terminal, daemon=True).start()
    wants = 'only their own kettle' if args.scenario == 'kettle' else 'every heat source'
    if args.compare:
        what = 'FLEX vs FLEX-V room'
    else:
        what = {'kettle': 'my kettle scenario', 'shortest': 'goal-only start'}.get(args.scenario, robot.scenario.name)
        what += f' · layout {args.layout}'
    llm = {'oracle': 'oracle', 'oracle:overgeneralize': 'oracle (always generalizes)'}.get(args.llm, args.llm.split(':', 1)[-1])
    extra = (' · LLM feature code' if args.code == 'llm' else '') + (" · paper's Mask" if args.mask == 'paper' else '')
    print('\n' + '═' * 66)
    print(f' FLEX robot · {what} · {llm} · {"FLEX-V" if args.method == "flexv" else "FLEX"}{extra}')
    print(f' The person wants: reach the goal, keep away from {wants}')
    if args.llm.startswith('oracle'):
        print(' (the oracle ignores your words and gives the expected edit)')
    elif args.live:
        print(f' Live: every sentence is sent to {llm} now (no saved answers)')
    print('═' * 66)
    score, _ = window.show()
    print(f'  Robot knows  {names(robot.start)}')
    print(f'  Keeps away   {robot.covers(robot.env)}')
    print(f'  Score        {score:.2f}   (1.00 is perfect)')
    print('  Type a correction, or "help".\n')

    try:
        if todo.empty():
            print('> ', end='', flush=True)
        while window.wait(0.05):
            while not events.empty():
                kind, *rest = events.get()
                if kind == 'step':
                    name, what, *secs = rest
                    slow = secs and secs[0] not in ('0 s', '1 s')
                    print(f'  {name:<11} {what}' + (f'   ({secs[0]})' if slow else ''))
                    window.status(f'{name}: {what}', AMBER)
                elif kind == 'ask':
                    window.status('Waiting for your answer in the terminal (type o or a, then Enter)', RED)
                    print(f'  → {rest[0].strip()} ', end='', flush=True)
                else:
                    busy.clear()
                    if kind == 'done':
                        window.on_new = False
                        score, before = window.show()
                        print(f'  Robot knows  {names(robot.features)}')
                        print(f'  Keeps away   {robot.covers(robot.env)}')
                        print(f'  Score        {before:.2f} → {score:.2f}\n')
                    else:
                        print(f'  Stopped: {rest[0]}\n  The robot keeps what it knew before.')
                        window.status('Stopped: see the terminal.', RED)
                    if todo.empty():
                        print('> ', end='', flush=True)
            if busy.is_set() or todo.empty():
                continue
            text, scripted = todo.get()
            text = text.strip()
            if scripted:
                if not window.wait(2):
                    break
                print(f'> {text}')
            word = text.lower().split()[0] if text else ''
            if word in ('quit', 'exit', 'q'):
                break
            elif word == 'help':
                print(HELP)
            elif word in ('new', 'back'):
                window.on_new = word == 'new'
                score, before = window.show()
                env = window.env()
                print('  Unseen layout (with a toaster)' if window.on_new else '  Training layout')
                print(f'  Keeps away   {robot.covers(env)}')
                print(f'  Score        {before:.2f} → {score:.2f}\n')
            elif word == 'features':
                weights = '   '.join(f'{f.name.replace("distance_to_", "").replace("_", " ")} {float(w):+.2f}'
                                       for f, w in zip(robot.features, robot.weights))
                print(f'  Robot knows  {weights}   (weight per feature; + means it keeps away)')
            elif word == 'demos':
                window.show_demos = not window.show_demos
                window.show()
            elif word == 'reset':
                robot.reset()
                window.on_new = False
                window.show()
                print(f'  Back to the start: the robot knows {names(robot.start)}.')
            elif word in ('map', 'place', 'remove', 'start', 'goal', 'save', 'load'):
                try:
                    edit_layout([word] + text.lower().split()[1:], robot, window)
                except IndexError:
                    print('  Something is missing there. Type "help" for examples.')
                except (ValueError, OSError, KeyError) as error:
                    print(f'  Could not do that: {error}. Type "help" for examples.')
            elif len(text.split()) == 1:
                print(f'  "{text}" is not a command. Type "help", or write a correction as a sentence.')
            elif text:
                window.status(f'Thinking about: "{text}"', AMBER)
                busy.set()
                threading.Thread(target=think, args=(text,), daemon=True).start()
                continue
            if todo.empty():
                print('> ', end='', flush=True)
    except (KeyboardInterrupt, p.error):
        pass
    print('\nBye.')
    os._exit(0)  # the input thread may still be waiting


if __name__ == '__main__':
    main()
