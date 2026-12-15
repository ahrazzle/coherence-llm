"""Read pinned local Git objects. Emit tabular provenance in the current audit directory.

Run from the audit repo with Python 3.11 and four directory arguments, in order
of the archive, original compression subtree, Python checkout and C++ checkout.
Local-only files are separately labeled and must be available for an exact replay.
"""
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys

archive, source, python, cpp = map(Path, sys.argv[1:])
A = '34386168c273a2083072fbe02b10c837df2c91e5'
S = '84e08c9d826bb343c04b97c467a88ad12721a38c'
P = 'c365f413f1e893261999912e7b8c5b48920c840e'
C = 'df149494900e079290f35e21cbe4f35c902a9ebb'
BASE = 'c87e616d31c7b9307d13674d6b045c593621d8e9'


def git(root, *args):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', root, *args]).decode().strip()


def tree(root, rev):
    return {s.split('\t')[1]: s.split()[2] for s in git(root, 'ls-tree', '-r', rev, '--', '.').splitlines()}


def history(root, span, tag):
    lines = git(root, 'log', '--reverse', '--relative', '--name-only', '--format=@@%cs%x09%H%x09%s',
                span, '--', '.').splitlines()
    paths = collections.defaultdict(list)
    for line in lines:
        if line.startswith('@@'):
            date, rev, subject = line[2:].split('\t', 2)
            commits.append((date, tag, rev, subject))
        elif line:
            paths[line].append(rev)
    return paths


def table(name, cols, rows):
    f = io.StringIO()
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(cols.split())
    w.writerows(rows)
    content = f.getvalue()
    if re.search(r'/(?:Users|home|private|var/folders)/|file:[/]{2}|://localhost', content):
        raise ValueError('nonportable output')
    target = Path(name)
    if target.exists() and target.read_text() != content:
        raise ValueError(f'{target} differs, use a fresh output directory')
    if not target.exists():
        target.write_text(content)
    print(name, len(rows), hashlib.sha256(content.encode()).hexdigest())


commits = []
rows = []
a, s, p, c = (tree(r, rev) for r, rev in [(archive, A), (source, S), (python, P), (cpp, C)])
ha = history(archive, A, 'archive')
hs = history(source, BASE + '..' + S, 'source')
hp = history(python, P, 'python')
hc = history(cpp, C + '^..' + C, 'cpp')
by_hash = {}
for tag, files in [('archive', a), ('python', p)]:
    for path, oid in files.items():
        by_hash.setdefault((tag, oid), []).append(path)


def record(tag, name, payload, oid='-', changes=()):
    digest = hashlib.sha256(payload).hexdigest()
    if name.endswith('.json'):
        json.loads(payload)
    rows.append([tag, name, len(payload), digest, oid, ','.join(changes) or '-',
                 *[';'.join(by_hash.get((key, oid), [])) or '-' for key in ('archive', 'python')]])


def capture(tag, root, objects, names, changes):
    selected = sorted(names)
    oids = [objects[name] for name in selected]
    blobs = subprocess.check_output(['git', '--no-optional-locks', '-C', root, 'cat-file', '--batch'],
                                    input=('\n'.join(oids) + '\n').encode())
    f = io.BytesIO(blobs)
    for name, oid in zip(selected, oids):
        head, kind, length = f.readline().split()
        if head.decode() != oid or kind != b'blob':
            raise ValueError(name)
        record(tag, name, f.read(int(length)), oid, changes.get(name, ()))
        f.readline()


capture('archive', archive, a, a, ha)
capture('source', source, s, hs, hs)
extra = ['clr_optimize/clr_optimize/rope_extend.py', 'clr_optimize/docs/PIPELINE_REFERENCE.md',
         'clr_optimize/journal/2026-04-07-clr-spectral-deployment-session.md',
         'clr_optimize/journal/2026-04-07-variance-is-not-information.md',
         'scripts/test_spectral_rope.py', 'clr_optimize/scripts/test_spectral_rope.py',
         'scripts/analysis/current_fold_long_context.py',
         'docs/analysis/FOLD_R36_SUPER_NATIVE_CONFIRMATION_RESULT_2026-08-28.md']
capture('prehistory', source, s, extra,
        {n: [git(source, 'log', '-1', '--format=%H', S, '--', n)] for n in extra})
local = git(source, 'ls-files', '--others', '--exclude-standard', '--',
            'results', 'scripts/analysis', 'docs/analysis').splitlines()
for name in local:
    if re.search(r'(2026-?(10|11|12)|/(diag_gate23|exp(2[4-9]|3[0-2])))', name) and name.endswith(('.py', '.json', '.md')):
        record('local-only', name, (source / name).read_bytes())
spectral = 'out/spectral_rope/spectral_rope_result.json'
record('ignored-prehistory', spectral, (source / spectral).read_bytes())
capture('python', python, p, [n for n in p if n.startswith(('coherence_llm/', 'results/', 'tests/', 'gates/'))], hp)
cpp_files = ['src/llama-model.cpp', 'src/llama-kv-cache-fold.cpp', 'src/llama-kv-cache-iswa.cpp',
             'src/llama-kv-cache.cpp', 'src/llama-context.cpp', 'src/models/gemma4-iswa.cpp']
capture('cpp', cpp, c, cpp_files, {n: [git(cpp, 'log', '-1', '--format=%H', C, '--', n)] for n in cpp_files})
table('COMPRESSION_COMMITS.tsv', 'date tree commit subject', sorted(commits, key=lambda row: row[0]))
table('COMPRESSION_FILES.tsv', 'tree path bytes sha256 blob commits_in_scope exact_archive_blobs exact_python_blobs', rows)
print(collections.Counter(r[0] for r in rows))
for folder in ('results/', 'gates/', 'papers/', 'audits/', 'clr_runtime/', 'clr_runtime_rs/', 'clr_optimize/', 'modalities/', 'docs/'):
    matches = [r for r in rows if r[0]=='archive' and r[1].startswith(folder)]
    print(folder, sum(r[-1]!='-' for r in matches), '/',len(matches),[r[1] for r in matches if r[-1]=='-'][:3])

# Context-specific readout. Keep the original metric names and precision.
context = []


def receipt(prefix):
    name, = [n for n in s if n.startswith('results/' + prefix) and n.endswith('.json')]
    return name, json.loads(git(source, 'show', S + ':./' + name))


def add(section, arm, field, metric, vals):
    context.append([name, section, arm, field, metric, ','.join(map(str, vals)), sum(vals) / len(vals)])


name, item = receipt('gate17_frontier')
for arm, result in item['part_d_rope_rebasing_64k']['arms'].items():
    probe = result['strict_64k_1n_n12']
    add('17D', arm, 'strict_64k_1n_n12', 'acc', [probe['hits'] / probe['n']])
for prefix in ('gate19_native', 'gate19b_'):
    name, item = receipt(prefix)
    for section, suite in item.items():
        if section.startswith('suite'):
            for arm, scores in suite['models'].items():
                for field, stats in scores.items():
                    if field.startswith(('needle_', 'kv_', 'wt_')):
                        for metric in ('acc', 'nll', 'ppl'):
                            if metric in stats:
                                add(section, arm, field, metric, [stats[metric]])


def contexts(section, arms, single=False):
    for arm, data in arms.items():
        runs = [data] if single else data['runs']
        for field in runs[0]:
            if field.startswith(('ctx', 'acc_')):
                metric = 'mean' if field.startswith('acc_') else 'nll'
                add(section, arm, field, metric, [r[field][metric] for r in runs])


name, item = receipt('gate19c_stage_1')
contexts('stage1a_mqar', item['stage1a_mqar'])
name, item = receipt('gate19c_stage_2')
for section in ('multiseed_3', 'long_49M_single_seed'):
    contexts(section, item['stage2_wikitext'][section], section.startswith('long_'))
for half in 'AB':
    name, item = receipt('gate19d_test1_main_' + half)
    contexts('test1_wikitext_49M', item['test1_wikitext_49M']['arms'])


def measures(root, prefix=''):
    if isinstance(root, dict):
        if 'mean' in root and isinstance(root['mean'], (int, float)):
            yield prefix, root['mean']
        else:
            for key, val in root.items():
                yield from measures(val, (prefix + '/' + key).lstrip('/'))


name, item = receipt('gate23a_foldcore')
for section in ('part1_wikitext2_lm_and_ood', 'part2_zero_shot_ood_virtual_memory'):
    for arm, scores in item[section]['summary'].items():
        for field, mean in measures(scores):
            add(section, arm, field, 'reported_mean', [mean])
first_context_rows = context
table('CONTEXT_ARMS.tsv', 'receipt section arm field metric values_in_receipt_order mean', context)

# Later runs reused backbones and training recipes. Matched descriptive controls only.
context = []
for prefix, section in [('gate19e_main', 'main_wikitext_49M'), ('gate19f_main', 'main_wikitext_49M'),
                        ('gate20b_main', 'main_wikitext_wall')]:
    name, item = receipt(prefix)
    contexts(section, item[section]['arms'])
name, item = receipt('gate20a_partial')
for arm, data in item['arms'].items():
    for field in ('ctx256_nll', 'ctx512_nll', 'ctx1024_nll'):
        values = [v[field] for v in data['runs']]
        if any(v is not None for v in values):
            add('partial', arm, field, 'nll', values)
table('CONTEXT_CONTROLS.tsv', 'receipt section arm field metric values_in_receipt_order mean', context)
rows = []
earlier = [n for n in s if n.startswith(('docs/FOLD_ALLOC_FIX_LADDER_', 'docs/FOLD_MULTINEEDLE_FIX_',
                                         'docs/LIVING_CACHE_', 'docs/analysis/fold_alloc_ladder_',
                                         'docs/analysis/living_cache_results_', 'artifacts/current_fold_long_context_',
                                         'docs/analysis/fold_promptside_gateC_multineedle_',
                                         'docs/analysis/fold_needle_baseline_results_'))] + ['FOLD_RUNTIME_README.md']
capture('prehistory', source, s, earlier,
        {n: [git(source, 'log', '-1', '--format=%H', S, '--', n)] for n in earlier})
table('EARLIER_FOLD_FILES.tsv', 'tree path bytes sha256 blob commits_in_scope exact_archive_blobs exact_python_blobs', rows)


# Pair evaluation-time sparse and full reads only within the same model arm.
means = {(r[0], r[2], r[3]): r[-1] for r in first_context_rows + context}
costs = [v - means[path, arm, 'ctx1024'] for (path, arm, field), v in means.items()
         if field == 'ctx1024_m78_k8' and re.match(r'results/gate(19[def]|20b)_', path)]
print('Paired k8 costs above zero', sum(v > 0 for v in costs), 'of', len(costs),
      'range', round(min(costs), 8), round(max(costs), 8))
