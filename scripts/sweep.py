#!/usr/bin/env python3
"""Run a Direction-A sweep over frozen Atom-JEPA features, several runs at a time.

Every run goes through finetune.py, so the splits, the masked loss, the metrics and the
best-epoch selection are identical to every other model in the project. Runs are forced to
`eval_test=false`: a sweep selects on validation and never reads the test labels.

Quote any override holding brackets, or zsh will try to expand it as a glob.

    python scripts/sweep.py layers   --jobs 5
    python scripts/sweep.py degrees  --jobs 5 --base 'model.layers=[4]'
    python scripts/sweep.py pool     --jobs 4 --base 'model.layers=[4]' 'model.degrees=[0,1,2]'
    python scripts/sweep.py head     --jobs 5 --seeds 1

Then read the results with scripts/aggregate_results.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
import random
import subprocess
import sys
import time

TASKS = ['regression', 'classification']


def layers_stage():
    """Which encoder block carries the CYP signal? 'last' is what the starter uses."""
    for layer in [1, 2, 3, 4, 5, 6, 7, 8, 'last']:
        yield f'A1_layer{layer}', {'model.layers': f'[{layer}]'}
    yield 'A1_all_concat', {'model.layers': 'all'}
    yield 'A1_all_scalarmix', {'model.layers': 'all', 'model.layer_mix': 'scalar_mix'}


def degrees_stage():
    """Does the geometry in the l>0 channels help, or are the l=0 scalars enough?"""
    for name, degrees in [('l0', '[0]'), ('l0_l1', '[0,1]'), ('l0_l1_l2', '[0,1,2]'),
                          ('l1_l2', '[1,2]')]:
        yield f'A3_{name}', {'model.degrees': degrees}


def pool_stage():
    """Mean pooling dilutes a pharmacophore over ~45 atoms; can a head learn where to look?"""
    yield 'A4_mean', {'model.source': 'pooled', 'model.pool': 'mean'}
    yield 'A4_atom_mean', {'model.source': 'per_atom', 'model.pool': 'mean'}
    yield 'A4_atom_sum', {'model.source': 'per_atom', 'model.pool': 'sum'}
    for heads in [1, 4]:
        for kind in ['attention', 'gated_attention']:
            yield (f'A4_{kind}_h{heads}',
                   {'model.source': 'per_atom', 'model.pool': kind, 'model.pool_heads': heads})


def loss_stage():
    """Direction C: neither default objective matches the metric its task is scored on.

    A stage entry may name the tasks it applies to; a regression loss on the classification
    task is a configuration error, not an experiment."""
    yield 'C1_mse', {}, ['regression']
    yield 'C1_huber', {'train.loss': 'huber'}, ['regression']
    yield 'C1_l1', {'train.loss': 'l1'}, ['regression']
    yield 'C1_softthr', {'train.loss': 'soft_threshold'}, ['regression']
    for aux in [0.03, 0.1, 0.3]:
        yield (f'C1_softthr_aux{aux}', {'train.loss': 'soft_threshold',
                                        'train.loss_aux': aux}, ['regression'])
    yield 'C2_bce', {}, ['classification']
    yield 'C2_posw_auto', {'train.pos_weight': 'auto'}, ['classification']
    for weight in [2.0, 3.0, 6.0]:
        yield f'C2_posw{weight}', {'train.pos_weight': weight}, ['classification']


def combine_stage():
    """Do the Direction-A readout and the Direction-C objective add up, or overlap?

    Measured separately against the same baseline the two gains were nearly equal (0.7304
    and 0.7299 from 0.7688), so the cross is measured. Each task keeps its own control
    first: AC_attn4_mse repeats A4_attention_h4 and doubles as a reproduction
    check.
    """
    attention = {'model.source': 'per_atom', 'model.pool': 'attention', 'model.pool_heads': 4}
    yield 'AC_attn4_mse', attention, ['regression']
    yield 'AC_attn4_softthr', {**attention, 'train.loss': 'soft_threshold'}, ['regression']
    yield ('AC_attn4_softthr_aux0.03', {**attention, 'train.loss': 'soft_threshold',
                                        'train.loss_aux': 0.03}, ['regression'])
    yield 'AC_attn4_bce', attention, ['classification']
    yield 'AC_attn4_posw3', {**attention, 'train.pos_weight': 3.0}, ['classification']
    yield 'AC_attn4_posw_auto', {**attention, 'train.pos_weight': 'auto'}, ['classification']


def head_stage(rng, n=20):
    """Random search over the head, free now that the encoder is cached."""
    for i in range(n):
        kind = rng.choice(['mlp', 'resmlp'])
        options = {'readout': kind,
                   'readout.hidden_dim': rng.choice([256, 512, 1024]),
                   'readout.dropout': rng.choice([0.0, 0.1, 0.2, 0.3]),
                   'model.readout_lr': rng.choice([3e-4, 1e-3, 3e-3]),
                   'train.weight_decay': rng.choice([1e-4, 1e-3, 1e-2, 1e-1]),
                   'train.batch_size': rng.choice([32, 64, 128])}
        options['readout.num_blocks' if kind == 'resmlp' else 'readout.num_layers'] = (
            rng.choice([1, 2, 3]))
        yield f'A5_rand{i:02d}', options


# The two readouts the A5 random search elected, three seeds each. Kept here rather than
# in a yaml because they are results, not defaults, and the two tasks disagree about which
# head to use. Full record in results/atom_jepa/validation_runs.csv.
#   regression       A5_rand07  0.6746 +/- 0.0091  against 0.6935 +/- 0.0065  (2.9 sigma)
#   classification   A5_rand11  0.3729 +/- 0.0064  against 0.3687 +/- 0.0111  (noise)
BEST_HEAD = {
    'regression': {'readout': 'mlp', 'readout.hidden_dim': 256, 'readout.num_layers': 2,
                   'readout.dropout': 0.1, 'model.readout_lr': 3.0e-4,
                   'train.weight_decay': 1.0e-3, 'train.batch_size': 128},
    'classification': {'readout': 'mlp', 'readout.hidden_dim': 512, 'readout.num_layers': 3,
                       'readout.dropout': 0.1, 'model.readout_lr': 3.0e-4,
                       'train.weight_decay': 1.0e-3, 'train.batch_size': 32},
}
# The representation every one of those numbers was measured on: Direction A's winner.
BEST_FEATURES = {'model.source': 'per_atom', 'model.layers': 'all',
                 'model.layer_mix': 'scalar_mix', 'model.degrees': '[0]',
                 'model.pool': 'attention', 'model.pool_heads': 4}


def polish_stage():
    """The two crossings the stage-by-stage search never ran.

    Each direction was screened on the readout current at the time, so `train.loss_aux` on
    the winning regression head and `pos_weight` on the winning classification head are
    still unmeasured. The first row of each task reproduces the winner, so the stage
    carries its own control.
    """
    reg = {**BEST_FEATURES, **BEST_HEAD['regression'], 'train.loss': 'soft_threshold'}
    cls = {**BEST_FEATURES, **BEST_HEAD['classification']}
    yield 'P0_reg_winner', reg, ['regression']
    yield 'P1_reg_aux003', {**reg, 'train.loss_aux': 0.03}, ['regression']
    yield 'P1_reg_aux01', {**reg, 'train.loss_aux': 0.1}, ['regression']
    yield 'P0_cls_winner', cls, ['classification']
    yield 'P2_cls_posw3', {**cls, 'train.pos_weight': 3.0}, ['classification']
    yield 'P2_cls_poswauto', {**cls, 'train.pos_weight': 'auto'}, ['classification']


def tdi_stage():
    """Direction D: does building the TDI label's own definition into the head pay?

    On training rows `is_TDI` is almost exactly
    `pIC50_TDI_condition - pIC50_direct_inhibition > 0.30` (AUC 0.962 on CYP2D6, 0.855 on
    CYP3A4). D1 builds that subtraction into the logit; D2 asks whether predicting the
    pre-incubation assay as a side task helps the direct one. `aux_pic50=0` separates the
    shape of the head from the extra supervision.

    Controls, three seeds each: AC_attn4_bce 0.3687 +/- 0.0111 for classification,
    AC_attn4_softthr 0.6935 +/- 0.0065 for regression.
    """
    for weight in (0.0, 0.1, 0.3):
        tag = f'{weight:g}'.replace('.', '')
        yield (f'D1_struct_aux{tag}',
               {'model': 'atom_jepa_tdi', 'model.tdi_head': 'true',
                'model.aux_pic50': weight}, ['classification'])
        yield (f'D2_multi_aux{tag}',
               {'model': 'atom_jepa_tdi', 'model.tdi_head': 'false',
                'model.aux_pic50': weight, 'train.loss': 'soft_threshold'},
               ['regression'])


def tdi_push_stage():
    """Two things the first Direction-D grid left open.

    That grid came out negative (0.3520 +/- 0.0022 against 0.3687 +/- 0.0111 on
    classification, nothing at all on regression), but two confounds remain on the
    classification side: the auxiliary weight was still the best at the top of the range
    tried, and every run used the default readout rather than BEST_HEAD. The regression
    half is settled and is not re-run.
    """
    base = {'model': 'atom_jepa_tdi', 'model.tdi_head': 'true'}
    head = BEST_HEAD['classification']
    for weight in (1.0, 3.0):
        tag = f'{weight:g}'
        yield (f'D3_struct_aux{tag}', {**base, 'model.aux_pic50': weight},
               ['classification'])
    for weight in (0.3, 1.0):
        tag = f'{weight:g}'.replace('.', '')
        yield (f'D4_besthead_aux{tag}', {**base, **head, 'model.aux_pic50': weight},
               ['classification'])

STAGES = {'layers': layers_stage, 'degrees': degrees_stage, 'pool': pool_stage,
          'head': head_stage, 'loss': loss_stage, 'combine': combine_stage,
          'tdi': tdi_stage, 'tdi_push': tdi_push_stage, 'polish': polish_stage}


def run(job, env, dry_run):
    name, task, seed, overrides = job
    # A stage may select another model with a bare `model` override; the others keep the
    # cached encoder.
    overrides = dict(overrides)
    model = overrides.pop('model', 'atom_jepa_cached')
    command = [sys.executable, '-u', 'finetune.py', f'model={model}',
               f'task={task}', f'seed={seed}', 'device=cpu', 'eval_test=false',
               f'model.name={name}_s{seed}'] + [f'{k}={v}' for k, v in overrides.items()]
    if dry_run:
        print(' '.join(command))
        return name, task, seed, 0
    start = time.time()
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode:
        print(f'FAILED {name} {task} seed={seed}\n{result.stdout[-1500:]}\n'
              f'{result.stderr[-1500:]}', flush=True)
    else:
        print(f'ok {name:24s} {task:14s} seed={seed} {time.time() - start:5.0f}s', flush=True)
    return name, task, seed, result.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=sorted(STAGES))
    p.add_argument('--jobs', type=int, default=5, help='Runs in parallel')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--tasks', nargs='+', default=TASKS, choices=TASKS)
    p.add_argument('--threads', type=int, default=2, help='Torch threads per run')
    p.add_argument('--base', nargs='*', default=[], metavar='KEY=VALUE',
                   help='Overrides every run in this stage carries, e.g. model.layers=[4]')
    p.add_argument('--random-seed', type=int, default=0, help='For the head search')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.jobs < 1 or args.seeds < 1:
        p.error('--jobs and --seeds must be positive')

    base = {}
    for item in args.base:
        if '=' not in item:
            p.error(f'--base takes KEY=VALUE, got {item!r}')
        key, value = item.split('=', 1)
        base[key] = value

    maker = STAGES[args.stage]
    configs = list(maker(random.Random(args.random_seed)) if args.stage == 'head' else maker())
    # A stage entry is (name, overrides) for both tasks, or (name, overrides, tasks).
    configs = [entry if len(entry) == 3 else (*entry, TASKS) for entry in configs]
    jobs = [(name, task, seed, {**base, **overrides})
            for (name, overrides, tasks), seed in itertools.product(configs, range(args.seeds))
            for task in tasks if task in args.tasks]
    if not jobs:
        p.error(f'stage {args.stage} has nothing to run for tasks {args.tasks}')
    print(f'{len(configs)} configurations over {args.seeds} seeds = {len(jobs)} runs, '
          f'{args.jobs} at a time', flush=True)

    env = {**os.environ, 'OMP_NUM_THREADS': str(args.threads),
           'MKL_NUM_THREADS': str(args.threads)}
    start = time.time()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda j: run(j, env, args.dry_run), jobs))
    failed = [r for r in results if r[3]]
    print(f'\n{len(results) - len(failed)}/{len(results)} runs finished in '
          f'{(time.time() - start) / 60:.1f} min', flush=True)
    if failed:
        print('Failed: ' + ', '.join(f'{n}/{t}/s{s}' for n, t, s, _ in failed))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
