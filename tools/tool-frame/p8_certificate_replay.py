#!/usr/bin/env python3
"""Offline run6 P8 certificate gate. No models, cards, network, or tool execution.

--run6 takes the pinned c96044 candidate-arm attachment, including its scheduler
EOS set. Only counts, coverage and a plane digest reach stdout.
--fixture instead reconstructs successors from TWO real-03 bash calls, never
sampled proposals. The optional private guard streams contain draft IDs; keep
them local, never attach them. Discard a stream if the replay exits unsuccessfully.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

from packed_grammar_p8 import digest, schedule

NAMES = ('named_bash', 'neutral_prose')
EXPECTED_ROUNDS = dict(zip(NAMES, (46, 170)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run6(bundle):
    def selected(table):
        return (row for row in bundle[table] if not row['warmup'])

    def key(row):
        return tuple(row[k] for k in ('workload', 'block', 'position', 'seed'))

    expected = [key(r) for r in schedule(4) if r['arm'] == 'B' and not r['warmup']]
    by_request = defaultdict(list)
    for row in selected('rounds'):
        by_request[key(row)].append(row)
    requests = list(selected('requests'))
    require([key(r) for r in requests] == expected and set(by_request) == set(expected),
            'incomplete, out-of-order, or duplicate measured B schedule')
    counts = Counter()
    offered, accepted = Counter(), Counter()
    for req in requests:
        name = req['workload']
        completion = req['completion_ids']
        require(digest(completion) == req['completion_sha256'], 'completion digest mismatch')
        frames = []
        prev_prefix = 0
        next_prefix = None
        for row in by_request[key(req)]:
            prefix, drafts, emitted = row['prefix_output_tokens'], row['proposed_ids'], row['committed_ids']
            require(0 <= prefix <= len(completion) and (next_prefix is None or prefix == next_prefix),
                    'discontinuous committed prefix')
            require((emitted or prefix == len(completion)) and completion[prefix:prefix+len(emitted)] == emitted,
                    'emitted IDs do not match request completion')
            require(0 <= row['accepted'] <= row['offered'] <= len(drafts) == row['ceiling']-1 <= 7
                    and drafts[:row['accepted']] == emitted[:row['accepted']], 'invalid proposal receipt')
            offered[name] += row['offered']
            accepted[name] += row['accepted']
            frames.append(dict(committed=completion[prev_prefix:prefix], drafts=drafts, emitted=emitted))
            prev_prefix, next_prefix = prefix, prefix + len(emitted)
        require(len(frames) == req['rounds'] and next_prefix == len(completion), 'incomplete request')
        counts[name] += len(frames)
        yield name, dict(named=name == NAMES[0], frames=frames)
    require(counts == EXPECTED_ROUNDS, 'not the retained 46 named / 170 neutral rounds')
    require(offered == dict(zip(NAMES, (322, 1082))) and accepted == dict(zip(NAMES, (218, 334))),
            'offered/accepted totals differ from run6')


def bash_calls(messages):
    for msg in messages:
        calls = msg.get('tool_calls') or []
        if msg['role'] != 'assistant' or len(calls) != 1 or calls[0]['function']['name'] != 'bash':
            continue
        text = '<｜DSML｜ invoke name="bash">\n'
        for k, v in json.loads(calls[0]['function']['arguments']).items():
            require(isinstance(v, str), 'non-string fixture argument')
            text += f'<｜DSML｜ parameter name="{k}" string="true">{v}</｜DSML｜ parameter>\n'
        yield NAMES[0], dict(named=True, text=text+'</｜DSML｜ invoke>\n</｜DSML｜ calls>')


TRACES = Path(__file__).resolve().parents[1] / 'agent-replay/traces'


def projection():
    blob = (TRACES / 'real-03.json.gz').read_bytes()
    require(hashlib.sha256(blob).hexdigest() == 'f64061e90d217c9b773b62438e54917cf86103bdf953de8d067fa632c7c94ec1',
            'wrong real-03 fixture')
    messages = json.loads(gzip.decompress(blob))['turns'][-1]['messages']
    calls = list(bash_calls(messages))
    require(len(calls) == 2, 'incomplete reconstructed trace')
    yield from calls
    prose = next(m['content'] for m in messages if m['role'] == 'assistant' and len(m.get('content', '')) > 5)
    yield NAMES[1], dict(named=False, text=prose)


def heldout():
    # Take only the actual reply slot between successive snapshots. Do not
    # count bootstrap history or infer the terminal reply of a trace.
    files = replies = 0
    for path in sorted(TRACES.glob('real-*.json.gz')):
        if not 41 <= int(path.name[5:7]) <= 64:
            continue
        files += 1
        turns = json.loads(gzip.decompress(path.read_bytes()))['turns']
        for before, after in zip(turns, turns[1:]):
            n = len(before['messages'])
            history = after['messages']
            require(history[:n] == before['messages'], 'broken held-out conversation')
            for call in bash_calls(history[n:n+1]):
                replies += 1
                yield call
    require((files, replies) == (28, 47), 'incomplete real-41..64 projection')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--helper', required=True, type=Path)
    ap.add_argument('--tokenizer', required=True, type=Path)
    stream = ap.add_mutually_exclusive_group()
    stream.add_argument('--guard-stream', type=Path, help='private new G2 file; sensitive proposal IDs')
    stream.add_argument('--splice-stream', type=Path, help='private new G3 file; adds compact suffix descriptors')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--run6', type=Path)
    src.add_argument('--fixture', action='store_true')
    src.add_argument('--held-out', action='store_true', help='reconstructed bash-call successors on real-41..64')
    args = ap.parse_args()
    if args.run6:
        raw = args.run6.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == '23e91d181284f88111a0e337be0707954087b39ca9c4a4dc4d1788157d215ecf',
                'not the c96044 candidate attachment')
        bundle = json.loads(raw)
        inputs = list(run6(bundle))
        stops = bundle['eos_ids']
        source = 'retained-run6'
    elif args.held_out:
        inputs, stops = list(heldout()), [1]
        source = 'real-41..64-reconstructed-successors'
    else:
        inputs, stops = list(projection()), [1]
        source = 'real-03-reconstructed-successors'
    env = os.environ.copy()
    env.pop('P8_PRIVATE_GUARD_STREAM', None)
    env.pop('P8_PRIVATE_SPLICE_STREAM', None)
    if args.guard_stream:
        env['P8_PRIVATE_GUARD_STREAM'] = str(args.guard_stream)
    if args.splice_stream:
        env['P8_PRIVATE_SPLICE_STREAM'] = str(args.splice_stream)
    proc = subprocess.run([args.helper.resolve(), args.tokenizer, *map(str, stops)],
                          input=''.join(json.dumps(data)+'\n' for _, data in inputs),
                          text=True, stdout=subprocess.PIPE, check=True, env=env)
    counts = defaultdict(Counter)
    ratios = defaultdict(list)
    named_hint = Counter()
    qualifying = Counter()
    words = 0
    for (name, _), line in zip(inputs, proc.stdout.splitlines(), strict=True):
        r = json.loads(line)
        states = Counter(r['states'])
        hits = states['certified'] + states['known_neutral']
        if name == NAMES[0]:
            hint = r['named_hint']
            require(sum(hint[k] for k in ('exact', 'by_veto', 'miss')) == states.total(),
                    'incomplete named hint classification')
            named_hint.update(hint)
            hits += hint['exact'] + hint['by_veto'] - hint['compact_hit_overlap']
            if args.splice_stream:
                hits += hint['splice_added_hits']
        for group in (name, 'combined'):
            counts[group].update(states)
            qualifying[group] += hits
            ratios[group].append(hits / states.total())
        words += r['compared_words']
        plane_sha = r['cumulative_plane_sha256']
    # c95980 publishes the first eight hex digits of the retained reader oracle
    # over the 216 measured verification frames + eight named admission rows.
    if args.run6:
        require(plane_sha.startswith('8b5d6180'), 'retained reader digest prefix mismatch')
    print(json.dumps(dict(source=source,
        scope='single shared mailbox; no device execution or per-rank observation',
        verification_words_compared=words, scalar_plane_sha256_including_admission=plane_sha,
        named_schema_hint=dict(named_hint),
        coverage={k: dict(rounds=c.total(), requests=len(ratios[k]), **c,
                          qualifying_by_either_or_parser_free=qualifying[k],
                          round_weighted_fraction=qualifying[k] / c.total(),
                          request_weighted_fraction=statistics.mean(ratios[k]))
                  for k, c in counts.items()}), indent=2))


if __name__ == '__main__':
    main()
