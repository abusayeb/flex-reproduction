import hashlib
import json
import os
import sys
import time
import urllib.request
from flex.config import CACHE_DIR, LLM_TIMEOUT, OLLAMA_HOST
from flex.features import distance_feature, goal_feature

THINK_CAP = 7000  # max thinking tokens, robot window only

def post_json(url, payload, headers, tries=5):
    data = json.dumps(payload).encode()
    headers = dict(headers)
    headers['Content-Type'] = 'application/json'
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as response:
                return json.loads(response.read())
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)

class LLM:
    name = 'base'

    def __init__(self, temperature=0.0, cache_file=None):
        self.temperature = temperature
        self.cache_file = cache_file
        self.cache = {}
        self.calls = []  # (tag, from cache) per call
        if cache_file and cache_file.exists():
            for line in cache_file.read_text().splitlines():
                record = json.loads(line)
                self.cache[record['key']] = record['reply']
        elif cache_file:
            print(f'  No saved replies for {self.name}: asking the model, replies go to {cache_file.name}')

    def chat(self, messages, tag='', info=None):
        # cache key: hash of model, temperature, messages
        text = json.dumps([self.name, self.temperature, 0, messages], sort_keys=True)
        variant = self.cache_variant(tag)
        if variant:  # keep different settings apart
            text = json.dumps([self.name, self.temperature, 0, messages, variant], sort_keys=True)
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in self.cache:
            self.calls.append((tag, True))
            return self.cache[key]

        self.tag = tag  # which FLEX step is asking
        reply = self.reply(messages)
        self.calls.append((tag, False))
        self.cache[key] = reply
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open('a') as f:
                record = {'key': key, 'tag': tag, 'messages': messages, 'reply': reply}
                f.write(json.dumps(record) + '\n')
        return reply

    def cache_variant(self, tag):
        return None  # same key as in the report

class Ollama(LLM):
    def __init__(self, model, **kwargs):
        self.model = model
        self.name = f'ollama:{model}'
        self.checked = False
        # None: the model's default, as in the report. The robot window sets it
        self.think_for = None
        super().__init__(**kwargs)

    def cache_variant(self, tag):
        if self.think_for is None:
            return None
        return 'think' if tag in self.think_for else 'no-think'

    def check_server(self):
        # stop clearly, so it isn't counted as an LLM error
        try:
            with urllib.request.urlopen(f'{OLLAMA_HOST}/api/tags', timeout=10) as response:
                models = [m['name'] for m in json.loads(response.read())['models']]
        except Exception:
            sys.exit(f'A reply for {self.name} is not in cache/ and Ollama is not running at {OLLAMA_HOST}.\n'
                     f'Start it with "ollama serve", then run again.')
        if self.model not in models and self.model + ':latest' not in models:
            sys.exit(f'A reply for {self.name} is not in cache/ and the model is not installed.\n'
                     f'Install it with "ollama pull {self.model}", then run again.')
        self.checked = True

    def reply(self, messages):
        if not self.checked:
            self.check_server()
        payload = {'model': self.model, 'messages': messages, 'stream': False,
                   'options': {'temperature': self.temperature}}
        if self.think_for is None:
            return post_json(f'{OLLAMA_HOST}/api/chat', payload, {})['message']['content']
        # Gemma can think forever, so cap it and retry without thinking
        payload['keep_alive'] = '30m'
        payload['think'] = getattr(self, 'tag', '') in self.think_for
        if payload['think']:
            payload['options']['num_predict'] = THINK_CAP
            answer = post_json(f'{OLLAMA_HOST}/api/chat', payload, {}, tries=2)
            if answer.get('done_reason') != 'length' and answer['message']['content'].strip():
                return answer['message']['content']
            print('  (the model thought too long without answering; asking again without thinking)', flush=True)
            payload['think'] = False
            del payload['options']['num_predict']
        return post_json(f'{OLLAMA_HOST}/api/chat', payload, {}, tries=2)['message']['content']

class OpenAI(LLM):
    def __init__(self, model, **kwargs):
        self.model = model
        self.name = f'openai:{model}'
        super().__init__(**kwargs)

    def reply(self, messages):
        payload = {'model': self.model, 'messages': messages, 'temperature': self.temperature}
        headers = {'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}
        answer = post_json('https://api.openai.com/v1/chat/completions', payload, headers)
        return answer['choices'][0]['message']['content']

class Oracle(LLM):
    # always gives the expected edit (an upper bound)
    name = 'oracle'

    def __init__(self, overgeneralize=False, **kwargs):
        self.overgeneralize = overgeneralize
        super().__init__(**kwargs)

    def chat(self, messages, tag='', info=None):
        # not cached: the same prompt can expect different edits
        self.calls.append((tag, False))
        scenario = info['scenario']
        features = info.get('features', [])

        if tag == 'add':
            already_there = False
            for name in features:
                if scenario.mentioned in name or scenario.hazard in name:
                    already_there = True
            if 'add' in scenario.ops and not already_there:
                return f'distance_to_{scenario.mentioned}\nThe addendum says the {scenario.mentioned} matters.'
            return 'NO NEW FEATURE'

        if tag == 'intent':
            return f"The human wants the agent to stay away from {scenario.hazard.replace('_', ' ')} objects."

        if tag == 'generalize':
            should_generalize = 'generalize' in scenario.ops or self.overgeneralize
            lines = []
            for name in features:
                if should_generalize and scenario.mentioned in name:
                    lines.append(f'{name} -> distance_to_{scenario.hazard}')
                else:
                    lines.append(f'{name} -> NO CHANGE')
            return '\n'.join(lines)

        if tag == 'mask':
            if 'mask' in scenario.ops and scenario.distractor in info['feature']:
                return '0'
            return '1'

        if tag == 'mfe_list':
            return '\n'.join(f'distance_to_{o} (0.8)' for o in scenario.object_types)

        if tag == 'usf_list':
            return f'distance_to_goal (1.0)\ndistance_to_{scenario.hazard} (0.9)'

        if tag == 'codegen':
            name = info['feature']
            if 'goal' in name:
                feature = goal_feature()
            else:
                feature = distance_feature(name.replace('distance_to_', ''))
            return f'Feature name: "{feature.name}"\nFeature code:\n```python\n{feature.code}\n```'

        raise ValueError(tag)

def make_llm(spec, temperature=0.0):
    # spec: oracle, oracle:overgeneralize, ollama:<model> or openai:<model>
    if spec == 'oracle':
        return Oracle(temperature=temperature)
    if spec == 'oracle:overgeneralize':
        return Oracle(overgeneralize=True, temperature=temperature)
    kind, model = spec.split(':', 1)
    cache_file = CACHE_DIR / (spec.replace(':', '_').replace('/', '_') + f'_t{temperature}.jsonl')
    if kind == 'ollama':
        return Ollama(model, temperature=temperature, cache_file=cache_file)
    if kind == 'openai':
        return OpenAI(model, temperature=temperature, cache_file=cache_file)
    raise ValueError(f'unknown model {spec}')
