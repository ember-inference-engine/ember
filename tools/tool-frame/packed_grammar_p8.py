# SPDX-License-Identifier: Apache-2.0
"""No-export DeepSeek V4.1 C1/TP4 P8 diagnostic, not a serving benchmark.

Warm both paths, then replay A/B/B/A in one prepared native GraphExecutor. A is
stock fused P8; B includes the proposal, synchronized mailbox, native DSML
helper round trip, mask upload and verification. The helper sends a full plane
after reset or a width change, otherwise only the span differing from its last
reply. Uploads are determined separately against the last verified device
plane. No tool is executed. Run with the recipe on PYTHONPATH.
"""

import argparse
from importlib.util import find_spec
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace


FUSED = 'packed-speculative1x8-drafts7-tokens8'
PROPOSE = 'packed-proposal1x8-drafts7'
VERIFY = 'packed-verify1x8-drafts7-tokens8'
PLANE = 'packed_grammar_mask'
P8 = ('speculative', 1, 8, 8, 7)
WORDS = 4040  # int32 words per row for the prepared 129280-token vocabulary
NEUTRAL = b'\xff' * (WORDS * 4 * 8)
LIMIT = 64
FLAGS = ('--gpus', '0,1,2,3', '--max-concurrency', '1', '--prefill-chunk-size', '128',
         '--speculative-method', 'dspark', '--mtp-only', '--mtp-draft-tokens', '7',
         '--speculative-token-capacity', '8', '--speculative-graph-budget', '2',
         '--vocabulary-parallel-sampling', '--split-speculative', 'both', '--packed-grammar')
CLOCK = time.perf_counter_ns

# Two fixed, non-thinking V4.1 text requests. The named tool is declared in
# the system turn; the generation tail is exactly the official forced-call
# tail (closed thinking marker, two newlines, open DSML calls block, newline).
# These are diagnostic prompts, not an HTTP chat-template implementation.
PROMPTS = {
    'named_bash': ('<｜begin▁of▁sentence｜><｜System｜>Available tool: '
                   '{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}},'
                   '"required":["command"]}}. Write a DSML invoke with its command parameter.'
                   '<｜User｜>Call bash to print the current working directory.'
                   '<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n'),
    'neutral_prose': ('<｜begin▁of▁sentence｜><｜User｜>Explain how a transformer generates text. '
                      'Compare attention and sampling with examples.<｜Assistant｜></think>'),
}


def digest(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}I', *ids)).hexdigest()


def schedule(blocks):
    for block in range(-1, blocks):
        for position, arm in enumerate('AB' if block < 0 else 'ABBA'):
            for i, case in enumerate(PROMPTS):
                yield dict(block=block, warmup=block < 0, position=position, arm=arm,
                           workload=case, seed=61001 + (block + 1) * len(PROMPTS) + i)


def emit(file, data):
    print(json.dumps(data, allow_nan=False), file=file, flush=True)


def allowed(row, position, token):
    return bool(row[position * WORDS * 4 + token // 8] & (1 << (token % 8)))


class Masks:
    def __init__(self, child):
        self.child = child
        self._transport = None  # active bytes from the last complete helper reply
        self.resident = None  # only a successful verify establishes the first plane

    def send(self, **command):
        self.child.stdin.write(json.dumps(command, separators=(',', ':')).encode() + b'\n')
        self.child.stdin.flush()

    def reset(self, named, eos):
        self._transport = None
        self.send(reset=True, tool='bash' if named else None, starts_in_tool_calls=named,
                  stop_ids=list(eos), words=WORDS)
        if self.child.stdout.readline(32) != b'p8-span-v1\n':
            raise RuntimeError('native mask helper did not acknowledge request reset')

    def read(self, size):
        data = self.child.stdout.read(size)  # Popen buffered reader: exact size unless EOF
        if len(data) != size:
            raise RuntimeError('short native mask helper response')
        return data

    def rows(self, committed, drafts):
        start = CLOCK()
        self.send(committed=committed, drafts=drafts)
        sent = CLOCK()
        size, offset, length = struct.unpack('<III', self.read(12))
        header = CLOCK()
        if size != (len(drafts) + 1) * WORDS * 4 or size > len(NEUTRAL):
            raise ValueError(f'native mask helper returned wrong plane byte count: {size}')
        if offset % 4 or length % 4 or offset + length > size or (not length and offset):
            raise ValueError('invalid native mask helper patch range')
        previous = self._transport
        if (previous is None or len(previous) != size) and length != size:
            raise ValueError('native mask helper must send a full plane')
        patch = self.read(length)
        end = CLOCK()
        if length == size:
            data = patch
        elif length:
            view = memoryview(previous)
            data = b''.join((view[:offset], patch, view[offset+length:]))
        else:
            data = previous
        self._transport = data
        # Header wait includes native parsing and scheduling, not pure IPC time.
        return data, dict(helper_roundtrip_ns=end-start, helper_send_ns=sent-start,
                          helper_wait_header_ns=header-sent, helper_read_payload_ns=end-header,
                          helper_payload_bytes=length, helper_logical_bytes=size)

    def inspect_named(self, ids):
        self.send(completion=ids, tool='bash')
        return json.loads(self.child.stdout.readline())


@contextmanager
def native_masks(binary, tokenizer):
    with subprocess.Popen([binary.resolve(strict=True), tokenizer.resolve(strict=True)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            yield Masks(child)
            child.stdin.close()
            if child.wait(timeout=10) != 0:
                raise RuntimeError('native mask helper exited unsuccessfully')
        finally:
            if child.poll() is None:
                child.kill()


def check_helper(masks, eos=(1,)):
    masks.reset(True, eos)
    row, _ = masks.rows([], [])
    if any(allowed(row, 0, stop) for stop in eos):
        raise ValueError('forced DSML frame admitted EOS before generating the call')
    masks.reset(False, eos)
    control, _ = masks.rows([], list(eos[:1]))
    if control != NEUTRAL[:len(control)]:
        raise ValueError('unconstrained control was not neutral')
    offset, patch = changed_span(control[:len(row)], row)
    restored = bytearray(control[:len(row)])
    restored[offset:offset+len(patch)] = patch
    if not patch or restored != row or changed_span(row, row)[1]:
        raise ValueError('changed-span staging did not reproduce the native row')


def render(path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    for marker in ('<｜begin▁of▁sentence｜>', '<｜System｜>', '<｜User｜>', '<｜Assistant｜>', '</think>', '｜DSML｜'):
        if tokenizer.encode(marker, add_special_tokens=False).ids != [tokenizer.token_to_id(marker)]:
            raise ValueError(f'non-atomic V4.1 control marker {marker!r}')
    return {k: tokenizer.encode(v, add_special_tokens=False).ids for k, v in PROMPTS.items()}


def changed_span(previous, plane):
    """The single contiguous, word-aligned H2D range used by Ember."""
    if previous is None:
        return 0, plane
    if previous == plane:
        return 0, b''
    import numpy as np

    changed = np.frombuffer(previous, '<u4') != np.frombuffer(plane, '<u4')
    start = int(changed.argmax()) * 4
    end = len(plane) - int(changed[::-1].argmax()) * 4
    return start, plane[start:end]


def prepare_driver(group, storage):
    from ignition.cli.serve import _diagnostic_options
    from ignition.direct.scheduler import Layout, Scheduler

    model = group.model
    if (model.embedding_catalog or {}).get('targetless_graphs') != [PROPOSE]:
        raise ValueError('P8 requires only the split proposal to bypass native target embedding delivery')
    graphs = {g['name']: (i, g) for i, g in enumerate(model.manifest()['graphs'])}
    contracts = {g['graph']: g for g in model.server_config['model_contract']['graphs']}
    for graph, packed, confidence in ((FUSED, 8, 7), (PROPOSE, 1, 7), (VERIFY, 8, 0)):
        g = graphs[graph][1]
        if (g['kind'], g['batch_capacity'], g['token_capacity'], g['packed_token_capacity'],
                g['draft_tokens'], g['confidence_width']) != ('speculative', 1, 8, packed, 7, confidence):
            raise ValueError(f'incompatible native graph descriptor for {graph}')
        # Compare the entire captured input ABI *and* the semantic staging
        # contract. No inference from a shared shape or a subset of names.
        expected = graphs[FUSED][1]['input_bindings']
        actual = g['input_bindings']
        if (expected != [b for b in actual if b['buffer_name'] != PLANE]
                or sum(b['buffer_name'] == PLANE for b in actual) != int(graph == VERIFY)
                or contracts[graph]['inputs'] != contracts[FUSED]['inputs']):
            raise ValueError(f'{graph}: incompatible fused/split staging contracts')
    if set(model.signatures[FUSED].inputs) != {b['buffer'] for b in contracts[FUSED]['inputs']}:
        raise ValueError('fused graph has inputs not supplied by the semantic packer')
    # Layout.of collapses equal shape keys (verify has the fused P8 key).
    # Project the real signatures *before* it selects semantic bindings.
    signatures = {k: v for k, v in model.signatures.items() if v.kind != 'speculative' or k == FUSED}
    layout = Layout.of(SimpleNamespace(signatures=signatures, buffers=model.buffers,
                                       server_config=model.server_config, max_active=model.max_active))
    if (layout.graphs.get(P8) != FUSED or layout.max_active != 1 or layout.capacity != 1
            or layout.vocabulary != WORDS * 32 or not layout.eos or layout.confidence_widths.get(FUSED) != 7):
        raise ValueError('expected single-slot vocabulary-parallel fused P8 scheduler contract')
    mailbox = model.buffers['packed_grammar_drafts']
    mask = model.buffers[PLANE]
    for buf, shape in ((mailbox, (1, 7)), (mask, (1, 8, WORDS))):
        if tuple(buf.shape) != shape or str(buf.dtype) != 'torch.int32' or not buf.is_contiguous():
            raise ValueError(f'incompatible P8 handoff buffer {tuple(buf.shape)} {buf.dtype}')
    # Never dereference a CUDA pointer on the CPU. CoreStorage's mapped
    # host view aliases precisely this registered publication allocation.
    host, = (r.host_view for r in storage.host_regions if not r.closed
             and r.address == mailbox.data_ptr() and r.nbytes == mailbox.nbytes)
    if host.device.type != 'cpu' or host.data_ptr() != mailbox.data_ptr() or host.shape != mailbox.shape:
        raise ValueError('draft mailbox has no matching mapped host view')
    disabled = [(name, 0, bytes(layout.capacity * 4)) for name in ('logprob_requested', 'logprob_token_id_counts')
                if name in model.buffers]
    layout = replace(layout, **_diagnostic_options(group, {}))
    return Scheduler(layout, prefix_cache=False), {k: i for k, (i, _) in graphs.items()}, host[0], disabled


def launch(executor, index, uploads, expected):
    fence = executor.submit(index, uploads)
    if fence != expected:
        raise RuntimeError(f'expected serial executor fence {expected}, got {fence}')
    deadline = time.monotonic() + 120
    while (completion := executor.poll()) is None:
        if time.monotonic() >= deadline:
            raise TimeoutError(f'graph {index} fence {fence} did not complete')
        time.sleep(.00001)
    if (completion.graph_index, completion.fence) != (index, fence):
        raise RuntimeError('native completion does not identify the submitted graph and fence')
    gpu = completion.gpu_ns
    # Native completions may expose the fixed 16-slot event array. Slots
    # identify ranks: never filter missing values and renumber the others.
    active = gpu[:4]
    if (len(gpu) not in (4, 16) or any(t is None or t <= 0 for t in active)
            or any(t is not None for t in gpu[4:])):
        raise RuntimeError(f'expected four positive rank event intervals and no inactive events, got {gpu}')
    return completion, dict(fence=fence, rank_gpu_ns=list(active), native_wall_ns=completion.wall_ns)


def _proposal_confidence(completion, request, token_capacity):
    """Require a device acknowledgement, not a scheduler completion, at the TP4 midpoint."""
    # The native transport has already checked the submitted graph/fence,
    # every rank's active vector agreement, and each rank's probabilities.
    # Bind the returned root row to the *live* C1 epoch and pre-verify counters.
    row = [request.generation, completion.fence, request.consumed, len(request.generated),
           -1, 1, 0, 0, 0, 0, 0, 0, -1, -1, 0, 1, *([-1] * token_capacity)]
    if request.slot != 0 or completion.records != [row]:
        raise RuntimeError(f'{PROPOSE} fence {completion.fence}: expected noncommitting acknowledgement '
                           f'{row}, got {completion.records}')
    confidence = completion.proposal_confidence
    if (confidence is None or len(confidence) != 1 or len(confidence[0]) != token_capacity - 1
            or not all(0 <= p <= 1 for p in confidence[0])):
        raise RuntimeError(f'{PROPOSE} fence {completion.fence}: invalid proposal confidence')
    survival = completion.speculative_survival
    if survival is not None and survival != [[-1.] * (token_capacity - 1)]:
        raise RuntimeError(f'{PROPOSE} fence {completion.fence}: proposal reported verifier observations')
    return confidence


def replace_upload(uploads, name, data):
    i, = (i for i, entry in enumerate(uploads) if entry[0] == name)
    if uploads[i][1] != 0 or len(uploads[i][2]) != len(data):
        raise ValueError(f'{name}: expected one whole C1 row at offset zero')
    uploads[i] = (name, 0, data)


def replay_one(meta, ids, scheduler, indices, mailbox, disabled, executor, masks):
    from ignition.direct.scheduler import Request, SamplingParameters

    started = CLOCK()
    named = meta['workload'] == 'named_bash'
    split = meta['arm'] == 'B'
    eos = scheduler.layout.eos
    admission = None
    if split:
        masks.reset(named, eos)
        if named:
            admission, _ = masks.rows([], [])
            if any(allowed(admission, 0, t) for t in eos):
                raise ValueError('forced-call admission mask permits EOS')
    seed = meta['seed']
    req = Request(seed, ids, LIMIT, SamplingParameters(seed=seed))
    scheduler.advance_to(CLOCK())
    scheduler.submit(req)
    seen = 0
    rounds = []
    first_launch = None
    while not req.done:
        tick = CLOCK()
        scheduler.advance_to(tick)
        step = scheduler.plan()
        if step is None or len(step.lanes) != 1 or step.lanes[0].request is not req:
            raise RuntimeError('C1 scheduler did not select the live request')
        speculative = step.kind == 'speculative'
        if speculative and (step.graph != FUSED or step.shape != P8):
            raise ValueError(f'unexpected decode plan: {step.graph} {step.shape}')
        uploads = scheduler.pack(step)
        if speculative and {u[0] for u in uploads} != {b['buffer'] for b in scheduler.layout.bindings[FUSED]}:
            raise ValueError('incomplete staged inputs for the planned P8 round')
        uploads.extend(disabled)
        if admission is not None and not speculative:
            if step.kind in ('init', 'restore'):
                replace_upload(uploads, 'admission_grammar_mask', admission)
                replace_upload(uploads, 'admission_grammar_enabled', struct.pack('<i', 1))
            elif step.kind in ('resume', 'prefill', 'terminal_prefill'):
                replace_upload(uploads, 'sampling_grammar_mask', admission)
        before = len(req.generated)
        info = {}
        if split and speculative:
            # Pack once for the *fused* logical round. In particular the
            # neutral sampling_grammar_mask restores ordinary Q after prefill.
            # The only verifier-only write is the conditional P plane.
            prop, info[PROPOSE] = launch(executor, indices[PROPOSE], uploads, step.sequence)
            midpoint = CLOCK()  # poll above has fenced all four producing streams
            confidence = _proposal_confidence(prop, req, scheduler.layout.completion_token_capacity)
            limit = step.lanes[0].tokens
            drafts = mailbox[:limit-1].tolist()
            plane, transport = masks.rows(req.generated[seen:], drafts)
            seen = before  # only the real committed prefix was consumed by the persistent parser
            if not named and plane != NEUTRAL[:len(plane)]:
                raise ValueError('ordinary prose acquired a constrained plane')
            plane += NEUTRAL[len(plane):]  # inactive tail also gets a defined row
            # The semantic inputs are resident. The executor independently
            # stages frame_index and submission_sequence for *each* graph:
            # verify uses the other half-frame and its own next fence.
            offset, update = changed_span(masks.resident, plane)
            verify_uploads = [*disabled, (PLANE, offset, update)] if update else disabled
            info.update(transport, host_midpoint_ns=CLOCK()-midpoint, drafts=drafts,
                        verify_mask_offset=offset, verify_mask_bytes=len(update))
            done, info[VERIFY] = launch(executor, indices[VERIFY], verify_uploads, prop.fence + 1)
            masks.resident = plane
            # The proposal is not a committed scheduler round. Verify owns
            # the authoritative token-vector record; proposal owns confidence.
            step.sequence = scheduler.sequence = req.last_use = done.fence
            gpu_ns = max(info[PROPOSE]['rank_gpu_ns']) + max(info[VERIFY]['rank_gpu_ns'])
        else:
            done, info[step.graph] = launch(executor, indices[step.graph], uploads, step.sequence)
            confidence = done.proposal_confidence
            gpu_ns = max(info[step.graph]['rank_gpu_ns'])
        scheduler.advance_to(CLOCK())
        scheduler.complete(step, done.records, gpu_ns, confidence=confidence)
        step_ns = CLOCK() - tick
        if first_launch is None:
            graph = PROPOSE if split and speculative else step.graph
            first_launch = dict(graph=graph, **info[graph])
        if req.error is not None:
            raise RuntimeError(f'{step.graph}: request {seed} failed: {req.error}')
        emitted_ids = req.generated[before:]
        if admission is not None and not speculative and any(not allowed(admission, 0, t) for t in emitted_ids):
            raise ValueError('prefill committed a token forbidden by the admission mask')
        if speculative:
            emitted, offered, accepted = map(int, done.records[0][8:11])
            if split and (drafts[:accepted] != emitted_ids[:accepted]
                          or any(not allowed(plane, i, t) for i, t in enumerate(emitted_ids))):
                raise ValueError('verify committed tokens contradict the published drafts or mask plane')
            rounds.append(dict(**meta, round=req.rounds, prefix_output_tokens=before,
                               ceiling=step.lanes[0].tokens, offered=offered, accepted=accepted,
                               emitted=emitted, ids=emitted_ids, step_wall_ns=step_ns, **info))
    elapsed = CLOCK() - started
    if not rounds:
        raise ValueError(f'{meta}: no P8 rounds')
    # Inspect both arms identically and keep parser errors as measurements.
    # A token-limit finish and an actual malformed frame are distinct outcomes.
    parsed = masks.inspect_named(req.generated) if named else {}
    return rounds, dict(**meta, request_wall_ns=elapsed, decode_step_wall_ns=sum(r['step_wall_ns'] for r in rounds),
                        prompt_sha256=digest(ids), prompt_tokens=len(ids), completion_sha256=digest(req.generated),
                        ids=req.generated, rounds=len(rounds), finish=req.finish_reason, first_launch=first_launch,
                        output_tok_s=len(req.generated) * 1e9 / elapsed, **parsed)


def run(args, config_path):
    # Record the import roots actually selected by this interpreter. Do
    # not import compiler/GPU libraries before Ignition applies its environment.
    modules = ('ignition', 'hyperflare_recipes', 'flare_heliopause', 'b12x', 'flashinfer', 'tokenizers')
    sources = {name: str(Path(find_spec(name).origin).resolve()) for name in modules}
    from ignition.cli import environment, parse_args
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive, resolve_model, resolve_parameters
    from ignition.components.capacity import packed_speculative_shapes
    from ignition.parameters import explicit_flags_from_args
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    config = Configuration.load(config_path)
    if not args.check_options and not args.checkpoint.is_dir():
        raise ValueError('P8 requires a complete local checkpoint; downloads are disabled')
    model_arg = RECIPE.checkpoints[0].alias if args.check_options else str(args.checkpoint.resolve())
    argv = ['debug-serve', model_arg, '--config', str(config_path), *FLAGS]
    options = parse_args(argv, recipes=(RECIPE,))
    model = resolve_model(config, model_arg, recipes=(RECIPE,))
    params = resolve_parameters(model, options, config)
    s = params.speculation
    if (model.recipe is not RECIPE or s is None or not (s.mtp_only and s.packed_verification and s.adaptive)
            or not params.compiled_forwards or params.split_speculative != 'both' or not params.packed_grammar
            or not params.vocabulary_parallel_sampling or s.method != 'dspark' or s.draft_prefix_selection != 'gpu'
            or (params.max_concurrency, params.prefill_chunk, s.draft_tokens) != (1, 128, 7)
            or (1, 8) not in packed_speculative_shapes(1, 8, s.token_capacity, s.graph_budget)):
        raise ValueError('resolved parameters do not prepare the required compiled TP4 split and fused P8 paths')
    from flare_heliopause import EmbeddingTables
    if not getattr(EmbeddingTables, 'SUPPORTS_TARGETLESS_GRAPHS', False):
        raise RuntimeError('P8 requires the native targetless-engram patch; rebuild the Heliopause extension')
    if args.check_options:
        cells = list(schedule(1))
        for case in PROMPTS:
            measured = [c for c in cells if c['workload'] == case and not c['warmup']]
            if ''.join(c['arm'] for c in measured) != 'ABBA' or len({c['seed'] for c in measured}) != 1:
                raise ValueError('unmatched A/B/B/A schedule')
        if args.helper:
            render(args.tokenizer)
            with native_masks(args.helper, args.tokenizer) as masks:
                check_helper(masks)
        print(json.dumps(dict(args=argv, graphs=[FUSED, PROPOSE, VERIFY], schedule=cells,
                              dependency_sources=sources, checked_helper=bool(args.helper))))
        return
    if not model.cached(config.directory('hub_cache')):
        raise ValueError('incomplete local checkpoint; downloads are disabled')
    plan = derive(config, model, Host.discover(), gpus='0,1,2,3', parameters=params,
                  cache_states=1, explicit_flags=explicit_flags_from_args(options))
    if plan.world_size != 4 or len({(g.name, g.capability) for g in plan.gpus}) != 1:
        raise ValueError('P8 requires four identical local GPUs')
    environment.apply(config, plan.gpus, RECIPE.b12x_environment)
    # Check the *selected* producer before loading any weights. An unpatched
    # proposal leaves an older committed row in its native readback frame.
    from hyperflare_recipes.components import packed_speculation
    if not callable(getattr(packed_speculation, '_publish_proposal_completion', None)):
        raise RuntimeError('P8 requires the recipe patch hyperflare-recipes-d4acd272-proposal-completion.patch')
    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    if not callable(getattr(bootstrap, '_resident_embedding_catalog', None)):
        raise RuntimeError('P8 requires the recipe targetless-engram patch before graph preparation')
    import torch
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.source_identity import source_roots
    from ignition.preparation.tuning_replicas import prepare_recipe

    prompts = render(args.tokenizer)
    metadata = args.checkpoint / 'metadata' if (args.checkpoint / 'metadata').is_dir() else args.checkpoint
    if prompts != render(metadata / 'tokenizer.json'):
        raise ValueError('checkpoint tokenizer and signed mask tokenizer disagree on the fixed prompts')
    checkpoint_tokenizer = hashlib.sha256((metadata / 'tokenizer.json').read_bytes()).hexdigest()
    signed_tokenizer = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    # The upstream V4.1 tokenizer differs from the signed one only in its
    # spelling of the image placeholder. No image can appear in these cases.
    if checkpoint_tokenizer not in (signed_tokenizer, '81f64d1248a68ce3663e07ab3ee48b851e5df0e32d27cb98e4c9a268151e8d99'):
        raise ValueError('checkpoint tokenizer is not the known V4.1 tokenizer')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'plan.json').write_text(json.dumps(dict(scope=__doc__, args=argv, plan=plan.to_dict(),
        parameters=params.to_dict(), prompts=PROMPTS, max_new_tokens=LIMIT,
        tokenizer_sha256=signed_tokenizer, checkpoint_tokenizer_sha256=checkpoint_tokenizer,
        dependency_sources=sources), indent=2, default=str))
    with native_masks(args.helper, args.tokenizer) as masks:
        check_helper(masks)
        torch.cuda.set_device(0)
        storage = CoreStorage(world=4)
        try:
            # Match hyperflare_recipes.cli: Ignition propagates these roots to
            # peer ranks and hashes their Python sources into the forward-cache key.
            with source_roots((('hyperflare_recipes', Path(sources['hyperflare_recipes']).parent),)), storage:
                group = prepare_recipe(RECIPE.prepare, args.checkpoint, plan, compile_forwards=True,
                                       kernel_cache=config.directory('kernel_cache'), core_storage=storage,
                                       progress=lambda msg: print(msg, flush=True))
            with group, (args.output / 'rounds.jsonl').open('x') as rounds, (args.output / 'requests.jsonl').open('x') as requests:
                (args.output / 'preparation.json').write_text(json.dumps(group.memory_report, default=str))
                driver = prepare_driver(group, storage)
                executor = group.start_executor()
                for cell in schedule(args.blocks):
                    rows, receipt = replay_one(cell, prompts[cell['workload']], *driver, executor, masks)
                    for row in rows:
                        emit(rounds, row)
                    emit(requests, receipt)
        finally:
            for region in storage.host_regions:
                region.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='local Ignition config (empty config by default for CPU check)')
    parser.add_argument('--checkpoint', type=Path, default=Path('/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'))
    parser.add_argument('--output', type=Path, help='new receipt directory (must not exist)')
    parser.add_argument('--helper', type=Path, help='built ember-core packed_grammar_p8 example executable')
    parser.add_argument('--tokenizer', type=Path, help='signed V4.1 tokenizer.json for the native mask helper')
    parser.add_argument('--blocks', type=int, default=4, help='measured A/B/B/A blocks after warming both arms')
    parser.add_argument('--check-options', action='store_true', help='CPU: resolve fixed recipe and pairing; '
                        'also exercise the actual helper if --helper and --tokenizer are supplied')
    args = parser.parse_args()
    if (args.blocks < 1 or bool(args.helper) != bool(args.tokenizer) or not args.check_options
            and not (args.config and args.helper and args.output)):
        parser.error('require positive --blocks, paired --helper/--tokenizer and, on GPU, --config/--output/--helper')
    if args.config:
        run(args, args.config)
    else:
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / 'empty.toml'
            config.touch()
            run(args, config)


if __name__ == '__main__':
    main()
