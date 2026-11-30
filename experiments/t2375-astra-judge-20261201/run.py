"""Score each distinct archived candidate prompt in a fresh ephemeral Codex turn."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import queue
import random
import subprocess
import tempfile
import threading
import tomllib

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/2026-11-22-t2375-full-lookahead/audit.jsonl'
OUTPUT = ROOT / 'results/2026-12-01-t2375-astra-judge/predictions.jsonl'
MODEL = 'gpt-6.2-astra'
EFFORT = 'medium'


def prompt_key(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class Judge:
    def __init__(self, directory):
        self.directory = directory
        cmd = ['codex', 'app-server', '--stdio']
        for feature in ['shell_tool', 'apps', 'plugins', 'hooks', 'unified_exec',
                        'skill_search', 'memories', 'multi_agent', 'multi_agent_v2']:
            cmd += ['--disable', feature]
        cmd += ['--enable', 'skip_host_skill_discovery', '-c', 'web_search="disabled"',
                '-c', 'model_reasoning_effort="medium"', '-c', 'project_doc_max_bytes=0']
        config_path = Path.home() / '.codex/config.toml'
        if config_path.exists():
            for name in tomllib.loads(config_path.read_text()).get('mcp_servers', {}):
                cmd += ['-c', f'mcp_servers.{name}.enabled=false']
        self.process = subprocess.Popen(cmd, cwd=directory, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=None,
                                        text=True, bufsize=1)
        self.inbox = queue.Queue()
        self.thread = threading.Thread(target=self.read_events, daemon=True)
        self.thread.start()
        self.sequence = 0
        self.rpc('initialize', {'clientInfo': {'name': 'feature-judge', 'version': '1'},
                                'capabilities': {'experimentalApi': True}})
        self.send({'method': 'initialized'})

    def read_events(self):
        for line in self.process.stdout:
            self.inbox.put(json.loads(line))
        self.inbox.put(None)

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + '\n')
        self.process.stdin.flush()

    def next_event(self):
        event = self.inbox.get(timeout=180)
        if event is None:
            raise RuntimeError('Codex app server exited')
        return event

    def rpc(self, method, params):
        self.sequence += 1
        self.send({'method': method, 'id': self.sequence, 'params': params})
        while True:
            event = self.next_event()
            if event.get('id') == self.sequence:
                if 'error' in event:
                    raise RuntimeError(f'{method}: {event["error"]}')
                return event['result']

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=15)

    def classify(self, messages):
        assert messages[0]['role'] == 'system' and messages[-1]['role'] == 'user'
        start = self.rpc('thread/start', {
            'model': MODEL, 'allowProviderModelFallback': False, 'ephemeral': True,
            'cwd': self.directory, 'environments': [], 'approvalPolicy': 'never',
            'sandbox': 'read-only', 'baseInstructions': messages[0]['content'],
            'developerInstructions': '', 'selectedCapabilityRoots': []})
        assert start['model'] == MODEL and start['reasoningEffort'] == EFFORT, start['model']
        tid = start['thread']['id']
        history = []
        for message in messages[1:-1]:
            role = message['role']
            kind = {'user': 'input_text', 'assistant': 'output_text'}[role]
            history.append({'type': 'message', 'role': role,
                            'content': [{'type': kind, 'text': message['content']}]})
        self.rpc('thread/inject_items', {'threadId': tid, 'items': history})
        self.rpc('turn/start', {'threadId': tid, 'model': MODEL, 'effort': EFFORT,
                                'environments': [], 'input': [{'type': 'text',
                                'text': messages[-1]['content']}]})
        answers = []
        while True:
            event = self.next_event()
            params = event.get('params', {})
            if params.get('threadId') != tid:
                continue
            if event.get('method') == 'item/completed':
                item = params['item']
                if item['type'] == 'agentMessage':
                    answers.append(item['text'].strip())
                elif item['type'] not in ('userMessage', 'reasoning'):
                    raise RuntimeError(f'Unexpected judge action: {item["type"]}')
            if event.get('method') == 'turn/completed':
                if params['turn']['status'] != 'completed':
                    raise RuntimeError(str(params['turn'].get('error')))
                break
        if len(answers) != 1 or answers[0] not in ('[1]', '[0]'):
            raise ValueError(f'Invalid judge response: {answers!r}')
        self.rpc('thread/unsubscribe', {'threadId': tid})
        return dict(prompt_sha256=prompt_key(messages), model=start['model'],
                    reasoning_effort=start['reasoningEffort'], response=answers[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    prompts = {}
    for line in SOURCE.read_text().splitlines():
        case = json.loads(line)
        if case['arm'] == 'candidate':
            messages = case['messages']
            prompts[prompt_key(messages)] = messages
    assert len(prompts) == 250
    done = set()
    if OUTPUT.exists():
        for line in OUTPUT.read_text().splitlines():
            r = json.loads(line)
            assert r['model'] == MODEL and r['reasoning_effort'] == EFFORT
            assert r['prompt_sha256'] in prompts and r['prompt_sha256'] not in done
            done.add(r['prompt_sha256'])
    keys = list(prompts)
    random.Random(2375).shuffle(keys)
    missing = [k for k in keys if k not in done][:args.limit]
    tasks = queue.Queue()
    for k in missing:
        tasks.put(k)
    lock = threading.Lock()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory, OUTPUT.open('a') as out:

        def work():
            judge = Judge(directory)
            try:
                while True:
                    try:
                        key = tasks.get_nowait()
                    except queue.Empty:
                        break
                    result = judge.classify(prompts[key])
                    with lock:
                        out.write(json.dumps(result) + '\n')
                        out.flush()
                        done.add(key)
                        if len(done) % 10 == 0 or args.limit:
                            print(f'{len(done)}/250 unique prompts', flush=True)
            finally:
                judge.close()

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            workers = [pool.submit(work) for _ in range(min(len(missing), args.workers))]
            for worker in workers:
                worker.result()


if __name__ == '__main__':
    main()
