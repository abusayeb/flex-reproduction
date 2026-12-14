# The robot experiment: FLEX on the paper's 7 KitchenWorld scenarios x 5 layouts, with
# "Don't burn yourself on the stove." The robot window replays any run from cache/.
#
#   python -m scripts.run_robot                                 oracle, seconds
#   python -m scripts.run_robot ollama:gemma4:26b               Gemma 4, hours the first time
#   python -m scripts.run_robot ollama:gemma4:26b template      template feature code
#   python -m scripts.run_robot ollama:gemma4:26b llm default   Gemma's default thinking, as in the report
#   python -m scripts.run_robot ollama:gemma4:26b template key-steps intent   our Mask by intent
import sys
import time

from flex.editing import METHODS, flex_intent
from flex.experiment import file_tag, markdown_table, mean_and_error, run_one, save_results
from flex.llm import make_llm
from flex.scenarios import SCENARIOS, all_scenarios

SEEDS = range(5)


def covers_hazard(features, expected):
    # right if it keeps the goal and avoids every hot object (no kettle: stove = heat source)
    hot = {'distance_to_heat_source'} if 'distance_to_heat_source' in expected else \
        {'distance_to_heat_source', 'distance_to_stove'}
    return 'distance_to_goal' in features and bool(hot & set(features))


def short(features):
    return ', '.join(f.replace('distance_to_', '').replace('_', ' ') for f in features)


def main(spec='oracle', code='llm', think='key-steps', masking='paper'):
    llm, oracle = make_llm(spec), make_llm('oracle')  # oracle = the paper's expected edit
    if hasattr(llm, 'think_for') and think == 'key-steps':  # as in the robot window
        llm.think_for = {'generalize', 'mask'}
    started = time.time()
    rows = []
    for scenario in all_scenarios(['kitchen']):
        for seed in SEEDS:
            before = run_one(scenario, seed, lambda features, context: features, 'before', llm)
            method = flex_intent if masking == 'intent' else METHODS['FLEX']
            after = run_one(scenario, seed, method, 'FLEX', llm, code=code)
            after['expected'] = run_one(scenario, seed, METHODS['FLEX'], 'FLEX', oracle)['features']
            rows += [before, after]
            print(f'{scenario.name:<10} layout {seed}:  {short(before["features"]):<20} -> '
                  f'{short(after["features"]):<26} training {before["score"]:.2f} -> {after["score"]:.2f}   '
                  f'unseen {before["transfer"]:.2f} -> {after["transfer"]:.2f}   '
                  f'({time.time() - started:.0f} s so far)', flush=True)

    def column(method, key, scenario):
        return mean_and_error([r[key] for r in rows if r['method'] == method and r['scenario'] == scenario])

    body = []
    for scenario in SCENARIOS:
        runs = [r for r in rows if r['method'] == 'FLEX' and r['scenario'] == scenario]
        exact = sum(1 for r in runs if sorted(r['features']) == sorted(r['expected']))
        covers = sum(1 for r in runs if covers_hazard(r['features'], r['expected']))
        body.append([scenario, column('before', 'score', scenario), column('FLEX', 'score', scenario),
                     column('before', 'transfer', scenario), column('FLEX', 'transfer', scenario),
                     f'{exact}/{len(runs)}', f'{covers}/{len(runs)}'])
    new_calls = sum(1 for _, cached in llm.calls if not cached)
    md = (f'# Robot demo runs, LLM `{spec}`, feature code: {code}, thinking: {think}, Mask: {masking}\n\n'
          'KitchenWorld, the paper\'s seven scenarios, layouts 0-4, correction "Don\'t burn yourself on the stove."\n'
          'Mean ± standard error over the five layouts. "Exact edit" counts the runs that end with exactly the '
          'features the paper expects for that scenario (its Table 2). "Avoids the heat" counts the runs whose '
          'features keep the goal and cover every hot object in the room (with no kettle, "heat source" and '
          '"stove" are the same object).\n\n')
    md += markdown_table(['Scenario', 'Before (training)', 'FLEX (training)', 'Before (unseen)', 'FLEX (unseen)',
                          'Exact edit', 'Avoids the heat'], body)
    md += '\n## Every run\n\n'
    md += markdown_table(['Scenario', 'Layout', 'Before', 'After FLEX', 'Training', 'Unseen'],
                         [[b['scenario'], b['seed'], short(b['features']), short(a['features']),
                           f'{b["score"]:.2f} → {a["score"]:.2f}', f'{b["transfer"]:.2f} → {a["transfer"]:.2f}']
                          for b, a in zip(rows[::2], rows[1::2])])
    md += f'\nLLM calls: {new_calls} new, {len(llm.calls) - new_calls} from cache. Runtime {time.time() - started:.0f} s.\n'
    for r in rows:
        r.pop('log')  # already in cache/
    save_results(f'robot_{file_tag(spec, 0.0)}' + ('_template' if code == 'template' else '')
                 + ('_default_think' if think == 'default' else '')
                 + ('_mask_intent' if masking == 'intent' else ''), rows, md)
    print('\n' + md.split('\n## Every run')[0])


if __name__ == '__main__':
    main(*sys.argv[1:])
