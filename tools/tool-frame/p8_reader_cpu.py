"""CPU-only Engram reader witness; requires Python 3 and rustc, not Cargo/CUDA.

Pass a native checkout (c513e46a) or an overlay-applied copy:
    python3 tools/tool-frame/p8_reader_cpu.py before /path/to/native
    python3 tools/tool-frame/p8_reader_cpu.py after /path/to/patched-native

Compile verbatim native Rust items with plain CPU storage for mapped buffers and
step the real reader action deterministically instead of timing out a GPU run.
Publications by A and VERIFY model their device-side producers; there is no
publication by PROPOSE. This is not a GPU, disk I/O, or transport completion test.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def item(source, declaration):
    """Take an item through the closing brace at its declaration indentation."""
    starts = list(re.finditer(r'^([ ]*)' + re.escape(declaration) + r'(?=[ (:{<])', source, re.M))
    if len(starts) != 1:
        raise ValueError(f'expected one native declaration {declaration!r}, found {len(starts)}')
    start, = starts
    end = re.search(r'^' + start[1] + r'}$', source[start.end():], re.M)
    if end is None:
        raise ValueError(f'unterminated native declaration {declaration!r}')
    return source[start.start():start.end() + end.end()]


def native_items(root, before):
    src = root / 'helios/src'
    engram = (src / 'engram.rs').read_text()
    manifest = (src / 'execution/manifest.rs').read_text()
    transport = (src / 'execution/transport.rs').read_text()
    yield '#[derive(Clone, Copy, Debug, Eq, PartialEq)]'
    yield item(manifest, 'pub enum GraphKind')
    yield re.search(r'^const STAGING_FRAMES:.*?;$', engram, re.M)[0]
    for declaration in ['struct AdvisoryMailbox', 'enum Requests', 'impl Requests', 'struct Job',
                        'enum ReaderAction', 'fn next_reader_action', 'struct State', 'impl State',
                        'impl WorkerFrame', 'pub(crate) fn consumes']:
        if declaration == 'struct State':
            yield '#[derive(Clone, Copy, Default)]'
        elif declaration == 'enum ReaderAction':
            yield '#[derive(Debug, PartialEq, Eq)]'
        yield item(engram, declaration)
    shared = item(engram, 'impl Shared')
    yield 'impl Shared {' + item(shared, 'fn start') + item(shared, 'fn finish') + '}'
    yield "impl ResolvedUploads<'_> {" + item(transport, 'pub(super) fn stage') + '}'
    if before:
        if 'fn consumer_mask(' in engram or 'crate::engram::consumes(graph.kind)' not in transport:
            raise ValueError('before requires the original kind-only transport')
        yield '''fn selection(graphs: &[GraphDescriptor]) -> Vec<bool> {
            graphs.iter().map(|graph| consumes(graph.kind)).collect()
        }'''
    else:
        yield item(engram, 'pub(crate) fn consumer_mask')
        yield '''fn selection(graphs: &[GraphDescriptor]) -> Vec<bool> {
            assert_eq!(consumer_mask(graphs, &[]).unwrap(), [true, true, true]);
            consumer_mask(graphs, &[PROPOSE.to_owned()]).unwrap()
        }'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expect', choices=['before', 'after'])
    parser.add_argument('native', type=Path)
    args = parser.parse_args()
    before = args.expect == 'before'
    fixture = Path(__file__).with_suffix('.rs').read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'witness.rs'
        path.write_text('\n'.join(['#![allow(dead_code)]', 'mod witness {', fixture,
                                  'const BEFORE: bool = ' + str(before).lower() + ';',
                                  *native_items(args.native, before), 'pub fn run() { main(); }',
                                  '}', 'fn main() { witness::run(); }']))
        binary = path.with_suffix('')
        subprocess.run(['rustc', '--edition=2024', str(path), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True, timeout=5)


if __name__ == '__main__':
    main()
