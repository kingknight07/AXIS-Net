#!/usr/bin/env python3
"""AXIS-Net for Alzheimer MRI staging  (study pipeline, v5; also keeps the v4 SORT / TADPOLE code paths).

Why AXIS-Net (evidence from the v4 Kaggle run, 5 seeds, official Falah test set):
  * the full ImageNet EfficientNet-B0 was the best model (98.34% acc); cutting it at stride 16 lost ~1.8 pp, and the
    randomly initialised SORT core on top added nothing (and added seed variance);
  -> AXIS keeps the WHOLE pretrained backbone and adds only parts that start as an exact no-op.

AXIS-Net = Adaptive-eXit, Inter-hemispheric-Symmetry network
  backbone  ImageNet EfficientNet-B0 (same weights as the B0 baseline), stochastic depth 0.1
  heads     two exits: after the stride-16 stage (112 ch) and at the end (1280 ch). Each exit = GAP + linear (exactly
            the baseline head) PLUS a symmetry-aware attention-pooling branch whose output layer is ZERO-initialised:
            K learned queries attend over the feature map; the attention logits get an extra learned term from the
            left-right asymmetry map |g - mirror(g)| (inter-hemispheric asymmetry). At initialisation AXIS == B0.
  training  class-weighted CE with label smoothing at both exits + self-distillation (final exit teaches the early
            exit, KL at T = 2) + Sharpness-Aware Minimisation (SAM, rho 0.05) + EMA; same data / augmentation /
            epochs / early stopping as every baseline
  inference full depth (final exit, or the mean of both exits if that is better on VALIDATION); optional early exit:
            a slice leaves at the stride-16 exit when its confidence >= tau, tau = the smallest value that loses no
            validation accuracy / macro-F1 -> real CPU latency saving on easy slices

Default run: ONLY AXIS on MRI, 5 seeds. Baseline numbers come from the previous v4 run:
  --baseline-results <dir of the v4 run, e.g. /kaggle/input/<dataset-made-from-v4-output>/sort_results>
      -> full paired statistics (hierarchical bootstrap, per-class CIs, McNemar, Friedman) against every baseline,
         after verifying that the test set and every seed's train/val split are identical;
  without it the per-seed numbers of the v4 log (embedded below) give seed-paired tests only.
Controls for the paper (run later, same seeds): --mri-models AXIS,B0-recipe,AXIS-noAttn,AXIS-noSD,AXIS-noSAM
  (B0-recipe = plain EfficientNet-B0 trained with the AXIS recipe: shows how much is architecture vs recipe).

Kaggle (GPU T4 x2, Internet ON):
    !python alzheimer_axis_kaggle.py --baseline-results /kaggle/input/<v4-output>/sort_results
    !python alzheimer_axis_kaggle.py --self-test              (synthetic data, CPU, no downloads)
Research code; not for diagnosis or clinical decision support.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import pickle
import platform
import random
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

# AXIS_KAGGLE_SCRIPT_MARKER_V5  (used to recognise this file when worker processes are launched)
# If you PASTE this script into a notebook cell, put command-line options here, e.g.
#   NOTEBOOK_ARGS = '--tadpole-csv /kaggle/input/tadpole/TADPOLE_D1_D2.csv'
NOTEBOOK_ARGS = ''
SCRIPT_MARKER = 'AXIS_KAGGLE_SCRIPT_MARKER_V5'

_PKG = {'torch': 'torch', 'torchvision': 'torchvision', 'timm': 'timm>=1.0.12', 'sklearn': 'scikit-learn',
        'scipy': 'scipy', 'numpy': 'numpy', 'pandas': 'pandas', 'matplotlib': 'matplotlib', 'PIL': 'Pillow'}


def ensure(mods):
    missing = [_PKG.get(m, m) for m in mods if importlib.util.find_spec(m) is None]
    if missing:
        print('Installing missing packages:', missing, flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', '-q', 'install', *missing])


ensure(list(_PKG))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageOps
from scipy import stats as sps
from scipy.fft import dctn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*does not have many workers.*')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- tasks and class schemes
MRI4 = ('Mild Demented', 'Moderate Demented', 'Non Demented', 'Very Mild Demented')
MRI3 = ('Mild+Moderate Demented', 'Non Demented', 'Very Mild Demented')
MERGE4TO3 = {0: 0, 1: 0, 2: 1, 3: 2}
TAD3 = ('CN', 'MCI', 'AD')
TASKS = ('mri', 'tadpole_full', 'tadpole_bio')
TASK_TITLE = {'mri': 'MRI slices', 'tadpole_full': 'TADPOLE - full features (incl. cognitive tests)',
              'tadpole_bio': 'TADPOLE - biomarkers + demographics only (no cognitive tests)'}

# module-level class scheme of the ACTIVE task (configure_task switches it; every process calls it per job)
TASK = {'name': None, 'modality': None}
CLASSES, NC = MRI4, 4
ORD_RANK = np.array([2, 3, 0, 1])   # severity rank of each class index
NORMAL_IDX = 2                      # the "no impairment" class (screening = everything else)
MERGE = False


def configure_task(task, merge=False):
    global CLASSES, NC, ORD_RANK, NORMAL_IDX, MERGE
    MERGE = bool(merge)
    if task == 'mri':
        if MERGE:
            CLASSES, ORD_RANK, NORMAL_IDX = MRI3, np.array([2, 0, 1]), 1
        else:
            CLASSES, ORD_RANK, NORMAL_IDX = MRI4, np.array([2, 3, 0, 1]), 2
        TASK['modality'] = 'image'
    elif task in ('tadpole_full', 'tadpole_bio'):
        CLASSES, ORD_RANK, NORMAL_IDX = TAD3, np.array([0, 1, 2]), 0
        TASK['modality'] = 'tab'
    else:
        raise ValueError(task)
    TASK['name'] = task
    NC = len(CLASSES)


def short_cls(c):
    return {'Mild Demented': 'Mild', 'Moderate Demented': 'Moderate', 'Non Demented': 'Non',
            'Very Mild Demented': 'VeryMild', 'Mild+Moderate Demented': 'Mild+Mod'}.get(c, c)


# ----------------------------------------------------------------------------- model registry
MRI_BASELINES = ('TinyViT_5M', 'EfficientNet_B0', 'MobileNetV3_L', 'SqueezeNet_1.1')
MRI_SORT = ('SORT', 'SORT-noSym', 'SORT-noRoute', 'SORT-noMoE', 'SORT-noOrd', 'SORT-StemOnly')
MRI_AXIS = ('AXIS', 'B0-recipe', 'AXIS-noAttn', 'AXIS-noSD', 'AXIS-noSAM')
MRI_ALL = MRI_BASELINES + MRI_SORT + MRI_AXIS
TAB_BASELINES = ('LogReg', 'HistGBM', 'XGBoost', 'MLP', 'FTTransformer')
TAB_SORT = ('SORT', 'SORT-noRoute', 'SORT-noMoE', 'SORT-noMissTok', 'SORT-noOrd')
SKLEARN_MODELS = ('LogReg', 'HistGBM', 'XGBoost')
TIMM_NAMES = {'TinyViT_5M': 'tiny_vit_5m_224.dist_in22k_ft_in1k', 'EfficientNet_B0': 'efficientnet_b0.ra_in1k',
              'MobileNetV3_L': 'mobilenetv3_large_100.ra_in1k'}
STEMS = {  # timm model, number of `blocks` kept (stride-16 cut), out channels
    'efficientnet_b0': ('efficientnet_b0.ra_in1k', 5, 112),
    'mobilenetv3_large_100': ('mobilenetv3_large_100.ra_in1k', 5, 112),
    'mobilenetv4_conv_small': ('mobilenetv4_conv_small.e2400_r224_in1k', 3, 96)}
ABLATION_TEXT = {
    'SORT-noSym': 'Bilateral-Symmetry Contrast removed',
    'SORT-noRoute': 'token routing removed: every recursion updates ALL tokens (same parameters, more compute)',
    'SORT-noMoE': 'MoE FFN replaced by ONE dense FFN with the SAME total parameter count',
    'SORT-noOrd': 'ordinal expected-cost loss removed (class-weighted cross-entropy only)',
    'SORT-StemOnly': 'pretrained trunk + global pooling + linear head (no SORT core at all)',
    'SORT-noMissTok': 'missing-value token removed: median imputation, the model cannot see what was not measured',
    'B0-recipe': 'plain EfficientNet-B0 (GAP + linear head, one exit) trained with the AXIS recipe (label smoothing, '
                 'stochastic depth, SAM): separates the recipe from the architecture',
    'AXIS-noAttn': 'symmetry-aware attention-pooling branches removed (both exits are GAP + linear)',
    'AXIS-noSD': 'single exit: no early exit head, no self-distillation',
    'AXIS-noSAM': 'trained without Sharpness-Aware Minimisation'}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TAU = 0.005   # 0.5 pp: smallest difference the report treats as practically non-zero
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e6e5e1', '#fcfcfb'
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6', '#c0447c', '#a8741a', '#3b9fb5', '#7a7974',
           '#5d8c2a', '#b33b3b', '#4a4a9c']


def is_sort(m): return m.startswith('SORT')


def is_axis(m): return m.startswith('AXIS') or m == 'B0-recipe'


def proposed_of(models):
    return 'AXIS' if 'AXIS' in models else ('SORT' if 'SORT' in models else None)


_LOG = {'prefix': '', 'fh': None}


def log(msg=''):
    line = f"{_LOG['prefix']}{msg}"
    print(line, flush=True)
    if _LOG['fh'] is not None:
        _LOG['fh'].write(line + '\n')
        _LOG['fh'].flush()


# ----------------------------------------------------------------------------- arguments
def in_notebook():
    return 'ipykernel' in sys.modules or 'google.colab' in sys.modules


def _default_root():
    for d in ('/kaggle/working', '/content'):
        if os.path.isdir(d):
            return d
    return os.getcwd()


def find_tadpole():
    for root in ('/kaggle/input', '/content', os.getcwd()):
        if os.path.isdir(root):
            for p in Path(root).rglob('TADPOLE_D1_D2.csv'):
                return str(p)
    return ''


def _csv(s): return [x.strip() for x in str(s).split(',') if x.strip()]


def parse_args(argv=None):
    root = _default_root()
    p = argparse.ArgumentParser(description='SORT study: MRI + TADPOLE, multi-seed, per-class statistics')
    t = p.add_argument_group('tasks')
    t.add_argument('--tasks', default='auto', help='comma list of mri,tadpole_full,tadpole_bio; auto = mri (+ both '
                   'TADPOLE tasks when the CSV is given or found under /kaggle/input)')
    t.add_argument('--quick', action='store_true', help='3 seeds, fewer models: a fast first look')
    g = p.add_argument_group('MRI data')
    g.add_argument('--source', choices=['hf', 'manifest', 'dir'], default='hf')
    g.add_argument('--manifest', default='', help='CSV: image_path,label,patient_id')
    g.add_argument('--data-dir', default='', help='--source dir: root; class = nearest parent folder name')
    g.add_argument('--patient-regex', default='', help='--source dir: regex, capture group 1 = patient ID')
    g.add_argument('--max-per-patient', type=int, default=0)
    g.add_argument('--merge-moderate', action='store_true', help='3-class MRI scheme (Moderate merged into Mild)')
    g.add_argument('--mri-split', choices=['auto', 'official', 'grouped'], default='auto',
                   help='official = the dataset\'s own train/test split (HF; literature-comparable); grouped = one '
                        'fixed patient/cluster-grouped 20%% test fold. auto: official for hf, grouped otherwise')
    g.add_argument('--keep-cross-split-duplicates', action='store_true',
                   help='official split: keep test images that duplicate a training image (default: removed)')
    g.add_argument('--near-bits', type=int, default=2)
    g.add_argument('--near-mse', type=float, default=3.0)
    g.add_argument('--near-min-std', type=float, default=8.0)
    g.add_argument('--image-size', type=int, default=224)
    e = p.add_argument_group('MRI external set (never used for training or selection)')
    e.add_argument('--external-dir', default='')
    e.add_argument('--external-manifest', default='')
    e.add_argument('--external-patient-regex', default='')
    e.add_argument('--external-max-per-patient', type=int, default=0)
    d = p.add_argument_group('TADPOLE')
    d.add_argument('--tadpole-csv', default='', help='path to TADPOLE_D1_D2.csv (ADNI; keep it private)')
    d.add_argument('--tad-min-coverage', type=float, default=0.5,
                   help='keep a variable if measured in >= this fraction of TRAIN+VAL visits (test never looked at)')
    d.add_argument('--tad-max-features', type=int, default=400)
    d.add_argument('--tad-baseline-only', action='store_true', help='one visit (baseline) per patient instead of all visits')
    s = p.add_argument_group('protocol')
    s.add_argument('--seeds', default='42,43,44,45,46')
    s.add_argument('--split-seed', type=int, default=42)
    s.add_argument('--val-frac', type=float, default=0.15, help='validation fraction of the training pool, per seed')
    s.add_argument('--bootstrap', type=int, default=2000)
    s.add_argument('--mri-models', default='AXIS', help='models to TRAIN on MRI (default: only AXIS). Choose from '
                   + ','.join(MRI_ALL))
    s.add_argument('--baseline-results', default='', help='output folder of the v4 run (contains mri/runs, '
                   'mri/prepared.npz, mri/splits.npz): its baseline runs are imported for paired statistics')
    s.add_argument('--import-models', default=','.join(MRI_BASELINES + ('SORT',)),
                   help='which runs to import from --baseline-results')
    s.add_argument('--tab-models', default=','.join(TAB_BASELINES + TAB_SORT))
    r = p.add_argument_group('training (identical recipe for every deep model of a modality)')
    r.add_argument('--epochs', type=int, default=40)
    r.add_argument('--patience', type=int, default=10)
    r.add_argument('--batch-size', type=int, default=64)
    r.add_argument('--tab-epochs', type=int, default=120)
    r.add_argument('--tab-patience', type=int, default=20)
    r.add_argument('--tab-batch-size', type=int, default=256)
    r.add_argument('--eval-batch-size', type=int, default=256)
    r.add_argument('--lr', type=float, default=1e-3, help='new (randomly initialised) parameters')
    r.add_argument('--backbone-lr-mult', type=float, default=0.3, help='pretrained parameters get lr x this')
    r.add_argument('--tab-lr', type=float, default=1e-3)
    r.add_argument('--weight-decay', type=float, default=0.05)
    r.add_argument('--warmup-epochs', type=float, default=2.0)
    r.add_argument('--ema', type=float, default=0.998, help='EMA decay of the evaluated weights (0 = off)')
    r.add_argument('--loss', choices=['effective', 'ce'], default='effective')
    r.add_argument('--effective-beta', type=float, default=0.999)
    r.add_argument('--max-weight-ratio', type=float, default=10.0)
    r.add_argument('--feature-dropout', type=float, default=0.1, help='TADPOLE: hide this fraction of measured '
                   'values during training (all deep tabular models)')
    r.add_argument('--no-augmentation', action='store_true')
    r.add_argument('--no-pretrained', action='store_true', help='smoke tests only')
    x = p.add_argument_group('AXIS-Net')
    x.add_argument('--axis-backbone', default='efficientnet_b0.ra_in1k', help='timm EfficientNet name (default = the '
                   'exact weights of the EfficientNet_B0 baseline)')
    x.add_argument('--exit-stage', type=int, default=4, help='early exit after backbone stage index (4 = stride 16)')
    x.add_argument('--drop-path', type=float, default=0.1)
    x.add_argument('--label-smoothing', type=float, default=0.1)
    x.add_argument('--sam-rho', type=float, default=0.05, help='0 disables SAM')
    x.add_argument('--exit-weight', type=float, default=0.5)
    x.add_argument('--kd-weight', type=float, default=1.0)
    x.add_argument('--kd-temp', type=float, default=2.0)
    x.add_argument('--attn-queries', type=int, default=4)
    x.add_argument('--no-tta', action='store_true', help='skip the secondary test-time-augmentation evaluation')
    c = p.add_argument_group('SORT')
    c.add_argument('--sort-stem', choices=list(STEMS), default='efficientnet_b0')
    c.add_argument('--sort-dim', type=int, default=160)
    c.add_argument('--sort-tab-dim', type=int, default=64)
    c.add_argument('--sort-heads', type=int, default=4)
    c.add_argument('--sort-keep', default='1.0,0.5,0.25', help='token keep fraction per recursion (R = length)')
    c.add_argument('--sort-experts', type=int, default=4, help='routed experts (plus one always-on shared expert)')
    c.add_argument('--sort-ord-weight', type=float, default=0.5)
    c.add_argument('--sort-balance', type=float, default=0.01, help='MoE load-balance loss weight')
    u = p.add_argument_group('runtime')
    u.add_argument('--parallel', type=int, default=0, help='worker processes; 0 = one per GPU')
    u.add_argument('--no-amp', action='store_true')
    u.add_argument('--deterministic', action='store_true')
    u.add_argument('--skip-edge', action='store_true')
    u.add_argument('--edge-runs', type=int, default=50)
    u.add_argument('--out', default=f'{root}/axis_results')
    u.add_argument('--preflight-only', action='store_true')
    u.add_argument('--self-test', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--worker-id', type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument('--claim-dir', default='', help=argparse.SUPPRESS)
    p.add_argument('--jobs', default='', help=argparse.SUPPRESS)
    if argv is None:
        argv = shlex.split(NOTEBOOK_ARGS) if in_notebook() else list(sys.argv[1:])
    a, unknown = p.parse_known_args(argv)
    if unknown:
        p.error(f'Unrecognised arguments: {unknown}')
    a.argv = list(argv)
    if a.quick:
        if '--seeds' not in argv:
            a.seeds = '42,43,44'
        if '--mri-models' not in argv:
            a.mri_models = 'AXIS'
        if '--tab-models' not in argv:
            a.tab_models = 'LogReg,HistGBM,FTTransformer,SORT,SORT-noRoute,SORT-noMissTok'
    try:
        a.seed_list = [int(x) for x in _csv(a.seeds)]
    except ValueError:
        p.error(f'--seeds must be integers, got {a.seeds!r}')
    if not a.seed_list or len(set(a.seed_list)) != len(a.seed_list):
        p.error('--seeds needs at least one seed and no repeats')
    try:
        a.keep = [float(x) for x in _csv(a.sort_keep)]
    except ValueError:
        p.error('--sort-keep must be comma-separated fractions')
    if not a.keep or a.keep[0] != 1.0 or any(not 0 < k <= 1 for k in a.keep):
        p.error('--sort-keep: fractions in (0,1], the first must be 1.0 (all tokens in the first pass)')
    if a.sort_dim % a.sort_heads or a.sort_tab_dim % a.sort_heads:
        p.error('--sort-dim and --sort-tab-dim must be divisible by --sort-heads')
    if a.sort_experts < 2:
        p.error('--sort-experts >= 2')
    if not 0.05 <= a.val_frac <= 0.5:
        p.error('--val-frac in [0.05, 0.5]')
    if a.bootstrap < 100:
        p.error('--bootstrap >= 100')
    if a.epochs < 1 or a.tab_epochs < 1 or a.batch_size < 2 or a.tab_batch_size < 2:
        p.error('epochs >= 1 and batch sizes >= 2')
    if not 0 <= a.ema < 1:
        p.error('--ema in [0, 1)')
    if a.image_size < 64 or a.image_size % 32:
        p.error('--image-size must be a multiple of 32 and >= 64')
    a.mri_model_list = _csv(a.mri_models)
    a.tab_model_list = _csv(a.tab_models)
    a.import_list = _csv(a.import_models)
    if any(m not in MRI_ALL for m in a.import_list):
        p.error(f'--import-models: choose from {MRI_ALL}')
    if a.sam_rho < 0 or not 0 <= a.label_smoothing < 0.5 or not 0 <= a.drop_path < 0.5 or a.kd_temp <= 0:
        p.error('sam-rho >= 0, label-smoothing in [0, 0.5), drop-path in [0, 0.5), kd-temp > 0')
    for lst, ok, flag in ((a.mri_model_list, MRI_ALL, '--mri-models'),
                          (a.tab_model_list, TAB_BASELINES + TAB_SORT, '--tab-models')):
        bad = [m for m in lst if m not in ok]
        if bad or len(set(lst)) != len(lst):
            p.error(f'{flag}: unknown or repeated names {bad}; choose from {ok}')
    if a.source == 'manifest' and not a.manifest and not a.self_test:
        p.error('--source manifest requires --manifest')
    if a.source == 'dir' and not a.data_dir and not a.self_test:
        p.error('--source dir requires --data-dir')
    if a.patient_regex and a.source != 'dir':
        p.error('--patient-regex requires --source dir')
    if a.external_dir and a.external_manifest:
        p.error('give --external-dir OR --external-manifest')
    if not a.tadpole_csv and not a.self_test:
        a.tadpole_csv = find_tadpole()
    if a.tasks == 'auto':
        a.task_list = ['mri']
    else:
        a.task_list = _csv(a.tasks)
        bad = [x for x in a.task_list if x not in TASKS]
        if bad or not a.task_list or len(set(a.task_list)) != len(a.task_list):
            p.error(f'--tasks: choose from {TASKS}')
    if any(x.startswith('tadpole') for x in a.task_list) and not a.tadpole_csv and not a.self_test:
        p.error('TADPOLE tasks need --tadpole-csv /path/TADPOLE_D1_D2.csv (ADNI download; see the docstring)')
    if a.mri_split == 'auto':
        a.mri_split = 'official' if a.source == 'hf' else 'grouped'
    if a.mri_split == 'official' and a.source != 'hf':
        p.error('--mri-split official needs --source hf (other sources have no official split)')
    a.patient_mri = bool(a.patient_regex) or a.source == 'manifest'
    return a


def models_for(a, task):
    lst = a.mri_model_list if task == 'mri' else a.tab_model_list
    if task != 'mri' and 'XGBoost' in lst and importlib.util.find_spec('xgboost') is None:
        lst = [m for m in lst if m != 'XGBoost']
    return lst


# ============================================================================= MRI data
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
POP8 = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def canonical(x): return ''.join(c for c in str(x).lower() if c.isalnum())


def label_to_int4(label):
    """Folder / label name -> 4-class MRI index (Mild 0, Moderate 1, Non 2, Very Mild 3)."""
    s = canonical(label)
    if s in ('0', '1', '2', '3'):
        return int(s)
    if s.startswith('verymild'):
        return 3
    if s.startswith('moderate'):
        return 1
    if s.startswith('non') or s in ('normal', 'cn', 'control', 'healthy'):
        return 2
    if s.startswith('mild'):
        return 0
    raise ValueError(f'Unrecognised label {label!r}')


def to_scheme(k4): return MERGE4TO3[k4] if MERGE else k4


def label_to_int(label): return to_scheme(label_to_int4(label))


def open_gray(path):
    with Image.open(path) as src:
        return ImageOps.exif_transpose(src).convert('L')


def fingerprints(gray):
    arr = np.asarray(gray)
    exact = hashlib.sha256(str(gray.size).encode() + arr.tobytes()).hexdigest()
    im32 = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coeff = dctn(im32, norm='ortho')[:8, :8].copy()
    med = np.median(coeff.ravel()[1:])
    coeff[0, 0] = med
    ph = int.from_bytes(np.packbits((coeff >= med).astype(np.uint8).ravel()).tobytes(), 'big')
    thumb = np.asarray(gray.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
    return exact, ph, thumb


class DSU:
    def __init__(self, n): self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx


class Data:
    """MRI: resized uint8 images + labels + group ids (patient, or visual cluster) + uid + pixel hash."""
    kind = 'image'

    def __init__(self, img, label, group, uid, sha):
        self.img, self.label, self.group, self.uid, self.sha = img, label, group, uid, sha

    def __len__(self): return len(self.label)

    def subset(self, idx):
        return Data(self.img[idx], self.label[idx], self.group[idx], self.uid[idx], self.sha[idx])

    def save(self, path):
        np.savez(path, img=self.img, label=self.label, group=self.group, uid=self.uid, sha=self.sha)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return Data(z['img'], z['label'].astype(np.int64), z['group'], z['uid'], z['sha'])


class TabData:
    """TADPOLE: X float32 [N, F] with NaN = not measured (raw units), labels, group = patient (RID)."""
    kind = 'tab'

    def __init__(self, X, label, group, uid, names, family):
        self.X, self.label, self.group, self.uid = X, label, group, uid
        self.names, self.family = names, family
        self.sha = uid

    def __len__(self): return len(self.label)

    def save(self, path):
        np.savez(path, X=self.X, label=self.label, group=np.asarray(self.group, dtype=str),
                 uid=np.asarray(self.uid, dtype=str), names=np.asarray(self.names, dtype=str),
                 family=np.asarray(self.family, dtype=str))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return TabData(z['X'].astype(np.float32), z['label'].astype(np.int64), z['group'], z['uid'], z['names'],
                       z['family'])


_DIGEST = {}


def digest(data):
    key = id(data)
    if key not in _DIGEST:
        h = hashlib.sha256(('\n'.join(map(str, data.sha.tolist())) + str(len(data))).encode())
        h.update(np.asarray(data.label).tobytes())
        if data.kind == 'tab':
            h.update(np.ascontiguousarray(data.X).tobytes())
            h.update('|'.join(map(str, data.names)).encode())
        _DIGEST[key] = h.hexdigest()
    return _DIGEST[key]


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]


def class_from_path(path, root):
    for part in reversed(path.relative_to(root).parts[:-1]):
        try:
            return label_to_int4(part)
        except ValueError:
            continue
    raise ValueError(f'No class folder above {path} (expected e.g. "Non Demented", "Mild Dementia", ...)')


def cap_per_patient(items, cap):
    """At most `cap` images per patient, evenly spaced inside the central 60% of the natural-sorted files."""
    by = {}
    for it in items:
        by.setdefault(it[2], []).append(it)
    out = []
    for lst in by.values():
        n = len(lst)
        if n > cap:
            lo, hi = int(0.2 * n), int(0.8 * n)
            pool = lst[lo:hi] if hi - lo >= cap else lst
            ix = np.unique(np.round(np.linspace(0, len(pool) - 1, cap)).astype(int))
            lst = [pool[i] for i in ix]
        out.extend(lst)
    out.sort(key=lambda it: natural_key(str(it[0])))
    return out


def scan_dir(root, regex, cap):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXT),
                   key=lambda p: natural_key(p.relative_to(root)))
    if not files:
        raise RuntimeError(f'No images under {root}')
    rx = re.compile(regex) if regex else None
    items, bad = [], []
    for p in files:
        lab = class_from_path(p, root)
        pid = None
        if rx is not None:
            m = rx.search(p.name) or rx.search(str(p.relative_to(root)))
            pid = ((m.group(1) if rx.groups else m.group(0)).strip() if m else '')
            if not pid:
                bad.append(str(p.relative_to(root)))
                continue
        items.append((p, lab, pid))
    if bad:
        raise ValueError(f'--patient-regex {regex!r} found no patient ID in {len(bad)} of {len(files)} files, e.g. '
                         f'{bad[:3]}. Refusing to guess (patient leakage risk).')
    if cap and rx is not None:
        items = cap_per_patient(items, cap)
    return root, items


def iter_sources(spec):
    """Yield (uid, label, patient_id or None, PIL grayscale)."""
    kind, name = spec['kind'], spec['name']
    if kind == 'dir':
        root, items = scan_dir(spec['dir'], spec['regex'], spec['cap'])
        for p, lab, pid in items:
            yield f'{name}:{p.relative_to(root).as_posix()}', to_scheme(lab), pid, open_gray(p)
        return
    if kind == 'manifest':
        df = pd.read_csv(spec['manifest'], dtype=str, keep_default_na=False)
        need = {'image_path', 'label'} | (set() if spec['pid_optional'] else {'patient_id'})
        if not need.issubset(df.columns):
            raise ValueError(f'Manifest needs columns {sorted(need)}')
        root = Path(spec['manifest']).resolve().parent
        for i, row in df.iterrows():
            path = Path(row.image_path)
            path = path if path.is_absolute() else root / path
            pid = row.patient_id.strip() if 'patient_id' in df.columns else ''
            if not pid and not spec['pid_optional']:
                raise ValueError(f'Missing patient ID on manifest row {i}')
            yield f'{name}:{i:06d}', label_to_int(row.label), pid or None, open_gray(path)
        return
    ensure(['datasets'])
    from datasets import load_dataset
    raw = load_dataset('Falah/Alzheimer_MRI')
    if not {'train', 'test'}.issubset(raw.keys()):
        raise RuntimeError('Expected Falah/Alzheimer_MRI train/test splits')
    names = raw['train'].features['label'].names
    if tuple(map(canonical, names)) != tuple(map(canonical, MRI4)):
        raise RuntimeError(f'Label metadata changed: {names}; refusing to assume the class order')
    for sp in ('train', 'test'):
        for i, ex in enumerate(raw[sp]):
            lab = int(ex['label'])
            if lab not in range(4):
                raise ValueError(f'Bad label {lab} at {sp}:{i}')
            yield f'{sp}_{i:05d}', to_scheme(lab), None, ImageOps.exif_transpose(ex['image']).convert('L')


def build_records(spec, size):
    recs = []
    for uid, label, pid, gray in iter_sources(spec):
        exact, ph, thumb = fingerprints(gray)
        img = np.asarray(gray.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
        recs.append({'uid': uid, 'label': label, 'pid': pid, 'sha256': exact, 'phash': ph, 'thumb': thumb, 'img': img})
        if len(recs) % 2000 == 0:
            log(f'  [{spec["name"]}] decoded {len(recs)} images')
    if not recs:
        raise RuntimeError('No images loaded')
    return recs


def near_pairs(ha, ta, hb, tb, upper_only, a):
    nb = len(hb)
    if len(ha) == 0 or nb == 0:
        return
    for lo in range(0, len(ha), 128):
        hi = min(len(ha), lo + 128)
        xor = np.ascontiguousarray(np.bitwise_xor(ha[lo:hi, None], hb[None, :]))
        dist = POP8[xor.view(np.uint8).reshape(hi - lo, nb, 8)].sum(axis=2)
        for u, v in zip(*np.nonzero(dist <= a.near_bits)):
            i, j = lo + int(u), int(v)
            if upper_only and j <= i:
                continue
            mse = float(np.mean((ta[i] - tb[j]) ** 2))
            if mse <= a.near_mse:
                yield i, j, mse


def audit_and_group(records, has_pid, out, a, tag='main'):
    """Exact duplicates (same pixels): one copy kept (all copies dropped if their labels conflict); near-duplicates
    (pHash + thumbnail MSE) linked; group = patient ID merged through duplicate links, else a visual cluster."""
    if has_pid and any(r['pid'] is None for r in records):
        raise RuntimeError('Patient-grouped mode but some records lack patient IDs')
    n_src = len(records)
    dsu, first_pid = DSU(n_src), {}
    for i, r in enumerate(records):
        if r['pid'] is not None:
            dsu.union(first_pid.setdefault(r['pid'], i), i)
    by_hash = {}
    for i, r in enumerate(records):
        by_hash.setdefault(r['sha256'], []).append(i)
    drop, dup_rows, amb_rows = set(), [], []
    for h, idxs in by_hash.items():
        if len(idxs) < 2:
            continue
        for i in idxs[1:]:
            dsu.union(idxs[0], i)
        if len({records[i]['label'] for i in idxs}) > 1:
            for i in idxs:
                drop.add(i)
                amb_rows.append({'uid': records[i]['uid'], 'label': records[i]['label'], 'sha256': h})
        else:
            for i in idxs[1:]:
                drop.add(i)
                dup_rows.append({'uid': records[i]['uid'], 'duplicate_of': records[idxs[0]]['uid']})
    keep = [i for i in range(n_src) if i not in drop]
    if not keep:
        raise RuntimeError('All images were removed by the duplicate audit')
    kept = [records[i] for i in keep]
    th = np.stack([r['thumb'] for r in kept]).astype(np.float32)
    ph = np.asarray([r['phash'] for r in kept], dtype=np.uint64)
    informative = th.reshape(len(kept), -1).std(axis=1) >= a.near_min_std
    cand = np.nonzero(informative)[0]
    nd_rows, n_links, n_conf = [], 0, 0
    for i, j, mse in near_pairs(ph[cand], th[cand], ph[cand], th[cand], True, a):
        ii, jj = int(cand[i]), int(cand[j])
        x, y = kept[ii], kept[jj]
        n_links += 1
        n_conf += int(x['label'] != y['label'])
        dsu.union(keep[ii], keep[jj])
        if len(nd_rows) < 50000:
            nd_rows.append({'uid_a': x['uid'], 'uid_b': y['uid'], 'pid_a': x['pid'], 'pid_b': y['pid'],
                            'label_a': x['label'], 'label_b': y['label'], 'mse': round(mse, 4)})
    for rows, name in ((dup_rows, 'exact_duplicates_dropped'), (amb_rows, 'label_conflicting_duplicates_dropped'),
                       (nd_rows, 'near_duplicate_links')):
        if rows:
            pd.DataFrame(rows).to_csv(out / f'{name}_{tag}.csv', index=False)
    members = {}
    for i in range(n_src):
        members.setdefault(dsu.find(i), []).append(i)
    name_of = {}
    for rt, mem in members.items():
        pids = sorted({records[i]['pid'] for i in mem if records[i]['pid'] is not None})
        name_of[rt] = (f'P:{pids[0]}' + (f'+{len(pids) - 1}' if len(pids) > 1 else '')) if pids else \
            'V:' + min(records[i]['uid'] for i in mem)
    groups = np.array([name_of[dsu.find(i)] for i in keep])
    sizes = Counter(groups.tolist())
    frac = max(sizes.values()) / len(groups) if len(groups) >= 200 else 0.0
    if frac > 0.30:
        raise RuntimeError(f'[{tag}] one group holds {frac:.0%} of all images; tighten --near-mse/--near-bits')
    n_pid = len({r['pid'] for r in kept if r['pid'] is not None})
    info = {'n_source': n_src, 'n_exact_dup_removed': len(dup_rows), 'n_conflict_removed': len(amb_rows),
            'n_near_links': n_links, 'n_near_label_conflicts': n_conf, 'n_usable': len(kept), 'n_groups': len(sizes),
            'n_patient_ids': n_pid}
    log(f'AUDIT[{tag}]: {n_src} images | {len(dup_rows)} exact duplicates removed | {len(amb_rows)} label-conflicting '
        f'duplicates removed | {n_links} near-duplicate links ({n_conf} label conflicts) | {len(kept)} usable | '
        f'{len(sizes)} groups' + (f' from {n_pid} patient IDs' if n_pid else ' (visual clusters; NO patient IDs)'))
    data = Data(np.stack([r['img'] for r in kept]), np.array([r['label'] for r in kept], dtype=np.int64), groups,
                np.array([r['uid'] for r in kept]), np.array([r['sha256'] for r in kept]))
    aux = {'sha_all': {r['sha256'] for r in records}, 'ph': ph, 'th': th, 'informative': informative,
           'pids': {r['pid'] for r in kept if r['pid'] is not None}, 'pid_kept': [r['pid'] for r in kept]}
    return data, aux, info


def remove_external_overlap(ext, ext_aux, main_aux, a, out):
    """Drop every external GROUP containing an image identical / near-identical to ANY main image or sharing a
    patient ID with the main dataset."""
    reason = {}
    for i in range(len(ext)):
        if ext.sha[i] in main_aux['sha_all']:
            reason[i] = 'exact duplicate of a main-dataset image'
        elif ext_aux['pid_kept'][i] is not None and ext_aux['pid_kept'][i] in main_aux['pids']:
            reason[i] = 'patient ID also in the main dataset'
    ce, cm = np.nonzero(ext_aux['informative'])[0], np.nonzero(main_aux['informative'])[0]
    for i, j, mse in near_pairs(ext_aux['ph'][ce], ext_aux['th'][ce], main_aux['ph'][cm], main_aux['th'][cm], False, a):
        reason.setdefault(int(ce[i]), 'near-duplicate of a main-dataset image')
    bad = {ext.group[i] for i in reason}
    drop = np.array([g in bad for g in ext.group])
    if drop.any():
        pd.DataFrame([{'uid': ext.uid[i], 'group': ext.group[i], 'reason': reason.get(i, 'same group as a flagged image')}
                      for i in np.nonzero(drop)[0]]).to_csv(out / 'external_overlap_removed.csv', index=False)
    kept = np.nonzero(~drop)[0]
    log(f'EXTERNAL OVERLAP: {len(reason)} flagged -> {int(drop.sum())} images in {len(bad)} groups removed; '
        f'{len(kept)} remain')
    if len(kept) == 0:
        raise RuntimeError('Every external image overlaps the main dataset')
    return ext.subset(kept), {'flagged': len(reason), 'removed_images': int(drop.sum())}


# ============================================================================= TADPOLE
COG_PAT = re.compile(r'^(CDR|ADAS|MMSE|RAVLT|FAQ|MOCA|Ecog|LDELTOTAL|DIGITSCOR|TRABSCOR|mPACC|LOGIMEM|NPI|GDS)', re.I)
META_PAT = re.compile(
    r'(^RID$|^PTID$|^VISCODE|^SITE$|^D[1-4]$|COLPROT|ORIGPROT|EXAMDATE|DATE|STAMP|VERSION|UID|FLDSTRENG|STATUS|QC|'
    r'^M$|^Month|^Years|_bl$|^DX|^PTETHCAT|^PTRACCAT|^PTMARRY|LONI|^VISNUM|^PHASE|^ID$|^IMAGE|^Unnamed)', re.I)
CORE_MRI = ('Ventricles', 'Hippocampus', 'WholeBrain', 'Entorhinal', 'Fusiform', 'MidTemp', 'ICV')
DEMO = ('AGE', 'PTGENDER', 'PTEDUCAT', 'APOE4')
PRIORITY = ('demographics', 'cognitive', 'MRI core volumes', 'CSF', 'FDG-PET', 'amyloid PET')


def tad_family(name):
    n = str(name)
    if n in DEMO:
        return 'demographics'
    if COG_PAT.match(n):
        return 'cognitive'
    if n in CORE_MRI:
        return 'MRI core volumes'
    if 'UPENNBIOMK' in n or n.upper().startswith(('ABETA', 'TAU', 'PTAU')):
        return 'CSF'
    if 'UCSFFSX' in n:
        return 'FreeSurfer cross-sectional'
    if 'UCSFFSL' in n:
        return 'FreeSurfer longitudinal'
    if 'BAIPETNMRC' in n or n.upper() == 'FDG':
        return 'FDG-PET'
    if 'AV1451' in n:
        return 'tau PET'
    if 'AV45' in n or n.upper() in ('PIB', 'FBB'):
        return 'amyloid PET'
    if 'DTIROI' in n:
        return 'DTI'
    return 'other'


def tad_label(v):
    """TADPOLE DX ('NL', 'MCI', 'Dementia', 'MCI to Dementia', ...) -> current stage (CN 0, MCI 1, AD 2) or -1."""
    s = str(v).strip()
    if not s or s.lower() in ('nan', 'none', '-4', '-1'):
        return -1
    cur = canonical(re.split(r'\bto\b', s, flags=re.I)[-1])
    if cur in ('nl', 'cn', 'normal', 'smc'):
        return 0
    if 'mci' in cur:
        return 1
    if cur in ('dementia', 'ad', 'alzheimers', 'alzheimer'):
        return 2
    return -1


DXCHANGE_TO_STAGE = {1: 0, 2: 1, 3: 2, 4: 1, 5: 2, 6: 2, 7: 0, 8: 1, 9: 0}


def tad_numeric(col):
    """Robust numeric parse: blanks / ' ' / '-4' (TADPOLE's missing code) -> NaN; '>1700' / '<8' (assay limits)
    -> the limit value. Returns (float array, fraction of non-blank entries that parsed)."""
    if pd.api.types.is_numeric_dtype(col):
        v = col.to_numpy(dtype=np.float64, na_value=np.nan)
        ok = 1.0
    else:
        s = col.astype(str).str.strip()
        blank = s.isin(['', 'nan', 'NaN', 'None', 'NA', 'N/A', '-4', '-4.0'])
        s2 = s.str.replace(r'^[<>]=?\s*', '', regex=True)
        v = pd.to_numeric(s2.where(~blank), errors='coerce').to_numpy(dtype=np.float64)
        nb = int((~blank).sum())
        ok = float(np.isfinite(v[~blank.to_numpy()]).mean()) if nb else 0.0
    v = v.copy()
    v[v == -4] = np.nan
    v[~np.isfinite(v)] = np.nan
    return v, ok


def load_tadpole_table(path, baseline_only):
    """-> DataFrame of candidate numeric features, labels, groups, uids (rows with a usable diagnosis only)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    if 'RID' not in df.columns:
        raise ValueError('TADPOLE CSV needs an RID column')
    n0 = len(df)
    if 'D1' in df.columns:
        d1 = pd.to_numeric(df['D1'], errors='coerce').fillna(0).astype(int) == 1
        if d1.any():
            df = df[d1]
    if 'DX' in df.columns:
        y = df['DX'].map(tad_label).to_numpy()
        src = 'DX'
    elif 'DXCHANGE' in df.columns:
        y = pd.to_numeric(df['DXCHANGE'], errors='coerce').map(DXCHANGE_TO_STAGE).fillna(-1).astype(int).to_numpy()
        src = 'DXCHANGE'
    else:
        raise ValueError('TADPOLE CSV needs a DX (or DXCHANGE) column')
    keep = y >= 0
    df, y = df[keep].reset_index(drop=True), y[keep]
    if baseline_only:
        if 'VISCODE' not in df.columns:
            raise ValueError('--tad-baseline-only needs VISCODE')
        bl = df['VISCODE'].astype(str).str.strip().str.lower() == 'bl'
        df, y = df[bl].reset_index(drop=True), y[bl.to_numpy()]
    rid = df['RID'].astype(str).str.strip()
    vis = df['VISCODE'].astype(str).str.strip() if 'VISCODE' in df.columns else pd.Series(np.arange(len(df))).astype(str)
    uid = (rid + '_' + vis + '_' + pd.Series(np.arange(len(df))).astype(str)).to_numpy()
    groups = ('RID:' + rid).to_numpy()
    feats, dropped = {}, {'meta/leakage': [], 'non-numeric': []}
    for c in df.columns:
        if c == 'PTGENDER':
            g = df[c].astype(str).str.strip().str.lower()
            feats[c] = np.where(g.str.startswith('m'), 1.0, np.where(g.str.startswith('f'), 0.0, np.nan))
            continue
        if META_PAT.search(c):
            dropped['meta/leakage'].append(c)
            continue
        v, ok = tad_numeric(df[c])
        if ok < 0.9:
            dropped['non-numeric'].append(c)
            continue
        feats[c] = v
    info = {'rows_in_file': n0, 'rows_with_label': len(df), 'label_source': src, 'n_patients': int(len(set(groups))),
            'dropped_meta_leakage': dropped['meta/leakage'], 'dropped_non_numeric': dropped['non-numeric']}
    return pd.DataFrame(feats), y.astype(np.int64), groups, uid, info


def select_tad_features(F, mode, trainval, a):
    """Choose variables using TRAIN+VAL rows only (the fixed test fold is never inspected)."""
    names = [c for c in F.columns if not (mode == 'bio' and tad_family(c) == 'cognitive')]
    sub = F.iloc[trainval][names]
    cov = sub.notna().mean()
    std = sub.std(skipna=True)
    ok = [c for c in names if cov[c] >= a.tad_min_coverage and np.isfinite(std[c]) and std[c] > 0]
    pri = [c for c in ok if tad_family(c) in PRIORITY]
    rest = sorted([c for c in ok if c not in pri], key=lambda c: (-cov[c], c))
    chosen = pri + rest[:max(0, a.tad_max_features - len(pri))]
    return chosen, {c: float(cov[c]) for c in chosen}


# ============================================================================= splits
def check_split(parts, data, n_total=None):
    for name, ix in parts.items():
        cnt = np.bincount(data.label[ix], minlength=NC)
        if cnt.min() == 0:
            raise ValueError(f'{name} split misses a class: {cnt.tolist()}')
    for x, z in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if set(data.group[parts[x]]) & set(data.group[parts[z]]):
            raise AssertionError(f'GROUP (patient) OVERLAP {x}/{z}')
        if set(data.uid[parts[x]]) & set(data.uid[parts[z]]):
            raise AssertionError(f'ROW OVERLAP {x}/{z}')
        if data.kind == 'image' and set(data.sha[parts[x]]) & set(data.sha[parts[z]]):
            raise AssertionError(f'EXACT IMAGE OVERLAP {x}/{z}')
    if n_total is not None:
        assert sum(len(v) for v in parts.values()) == n_total, 'split must partition the data'


def grouped_test_fold(y, g, split_seed):
    idx = np.arange(len(y))
    for c in range(NC):
        ng = len(set(g[y == c]))
        if ng < 5:
            raise ValueError(f'Only {ng} independent groups for {CLASSES[c]}; grouped split unsafe '
                             '(MRI: try --merge-moderate)')
        if ng < 20:
            log(f'WARNING: {CLASSES[c]} has only {ng} independent groups; its metrics will be noisy.')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        trval, test = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=split_seed).split(idx, y, g))
    return trval, test


def val_splits(data, trval, test, seeds, val_frac):
    y, g = data.label, data.group
    n0 = max(2, int(round(1.0 / val_frac)))
    splits = {}
    for s in seeds:
        parts = None
        for n in range(n0, 1, -1):          # first fold whose train AND val contain every class (rare classes)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                folds = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=s + 101).split(
                    trval, y[trval], g[trval])
                for tr_rel, va_rel in folds:
                    if (np.bincount(y[trval[va_rel]], minlength=NC).min() > 0 and
                            np.bincount(y[trval[tr_rel]], minlength=NC).min() > 0):
                        parts = {'train': np.sort(trval[tr_rel]), 'val': np.sort(trval[va_rel]), 'test': np.sort(test)}
                        break
            if parts is not None:
                if n != n0:
                    log(f'NOTE: seed {s}: validation fraction raised to 1/{n} so that every class appears in it')
                break
        if parts is None:
            raise ValueError('Cannot build a grouped validation split containing every class (too few groups)')
        check_split(parts, data)
        splits[s] = parts
    return splits


def save_splits(path, splits):
    arrs = {'test': next(iter(splits.values()))['test']}
    for s, p in splits.items():
        arrs[f'train_{s}'], arrs[f'val_{s}'] = p['train'], p['val']
    np.savez(path, **arrs)


def load_splits(path, seeds):
    z = np.load(path)
    test = z['test'].astype(np.int64)
    return {s: {'train': z[f'train_{s}'].astype(np.int64), 'val': z[f'val_{s}'].astype(np.int64), 'test': test}
            for s in seeds}


def split_table(data, parts):
    rows = []
    for c in range(NC):
        row = {'Class': CLASSES[c]}
        for k in ('train', 'val', 'test'):
            ix = parts[k][data.label[parts[k]] == c]
            row[k] = f'{len(ix)} / {len(set(data.group[ix]))}'
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================= task preparation (main process)
def task_dir(out, task):
    d = out / task
    d.mkdir(parents=True, exist_ok=True)
    return d


def prepare_mri(a, out):
    d = task_dir(out, 'mri')
    configure_task('mri', a.merge_moderate)
    spec = {'kind': a.source, 'name': 'main', 'manifest': a.manifest, 'dir': a.data_dir, 'regex': a.patient_regex,
            'cap': a.max_per_patient, 'pid_optional': False}
    log(f'[mri] loading {a.source} data ...')
    recs = build_records(spec, a.image_size)
    data, aux, info = audit_and_group(recs, a.patient_mri, d, a, 'main')
    del recs
    info['protocol'] = 'patient-grouped' if a.patient_mri else 'image-level (NO patient IDs)'
    if a.mri_split == 'official':
        is_test = np.array([u.startswith('test_') for u in data.uid])
        trval, test = np.nonzero(~is_test)[0], np.nonzero(is_test)[0]
        cross = set(data.group[trval]) & set(data.group[test])
        n_cross = int(np.isin(data.group[test], list(cross)).sum())
        info['official_test_images_linked_to_train'] = n_cross
        if n_cross and not a.keep_cross_split_duplicates:
            test = test[~np.isin(data.group[test], list(cross))]
            log(f'[mri] official split: removed {n_cross} test images that duplicate / near-duplicate a training image')
        elif n_cross:
            log(f'WARNING [mri]: {n_cross} official test images duplicate a training image (kept on request)')
            trval = trval[~np.isin(data.group[trval], list(cross))]
        info['split'] = 'official HF train/test; validation = grouped fraction of the official train set per seed'
    else:
        trval, test = grouped_test_fold(data.label, data.group, a.split_seed)
        info['split'] = 'ONE fixed grouped 20% test fold; grouped validation fraction of the rest per seed'
    splits = val_splits(data, trval, test, a.seed_list, a.val_frac)
    data.save(d / 'prepared.npz')
    save_splits(d / 'splits.npz', splits)
    ext_info = None
    if a.external_dir or a.external_manifest:
        espec = ({'kind': 'dir', 'name': 'ext', 'dir': a.external_dir, 'regex': a.external_patient_regex,
                  'cap': a.external_max_per_patient, 'manifest': '', 'pid_optional': True} if a.external_dir else
                 {'kind': 'manifest', 'name': 'ext', 'manifest': a.external_manifest, 'dir': '', 'regex': '', 'cap': 0,
                  'pid_optional': True})
        erecs = build_records(espec, a.image_size)
        ext, eaux, _ = audit_and_group(erecs, False, d, a, 'external')
        ext, ext_info = remove_external_overlap(ext, eaux, aux, a, d)
        ext.save(d / 'external.npz')
    info['external'] = ext_info
    info['n_images'] = len(data)
    (d / 'data_info.json').write_text(json.dumps(info, indent=1, default=str))
    return data, splits, info


def prepare_tadpole(a, out, tasks):
    """Both TADPOLE tasks share rows, labels, patients and the SAME split; they differ only in the variables."""
    configure_task('tadpole_full')
    log(f'[tadpole] reading {a.tadpole_csv}')
    Fall, y, groups, uid, info = load_tadpole_table(a.tadpole_csv, a.tad_baseline_only)
    tmp = TabData(np.zeros((len(y), 1), np.float32), y, groups, uid, np.array(['x']), np.array(['x']))
    trval, test = grouped_test_fold(y, groups, a.split_seed)
    splits = val_splits(tmp, trval, test, a.seed_list, a.val_frac)
    res = {}
    for task in tasks:
        mode = task.split('_')[1]
        names, cov = select_tad_features(Fall, mode, trval, a)
        if not names:
            raise RuntimeError(f'[{task}] no variable passes --tad-min-coverage {a.tad_min_coverage}')
        fam = np.array([tad_family(c) for c in names])
        X = Fall[names].to_numpy(dtype=np.float32)
        data = TabData(X, y, groups, uid, np.array(names), fam)
        d = task_dir(out, task)
        data.save(d / 'prepared.npz')
        save_splits(d / 'splits.npz', splits)
        fam_counts = Counter(fam.tolist())
        tinfo = dict(info, mode=mode, n_features=len(names), families=dict(fam_counts),
                     coverage_min=float(min(cov.values())), protocol='patient-grouped (RID)',
                     split='ONE fixed patient-grouped 20% test fold; patient-grouped validation fraction per seed',
                     features=names)
        if mode == 'bio' and any(tad_family(c) == 'cognitive' for c in names):
            raise AssertionError('cognitive variable leaked into the biomarker task')
        (d / 'data_info.json').write_text(json.dumps(tinfo, indent=1, default=str))
        log(f'[{task}] {len(y)} visits | {info["n_patients"]} patients | {len(names)} variables '
            f'({", ".join(f"{k} {v}" for k, v in sorted(fam_counts.items()))})')
        res[task] = (data, splits, tinfo)
    return res


def load_task(out, task, a):
    configure_task(task, a.merge_moderate)
    d = out / task
    data = Data.load(d / 'prepared.npz') if task == 'mri' else TabData.load(d / 'prepared.npz')
    splits = load_splits(d / 'splits.npz', a.seed_list)
    ext = Data.load(d / 'external.npz') if task == 'mri' and (d / 'external.npz').exists() and \
        (a.external_dir or a.external_manifest) else None
    return data, splits, ext


# ============================================================================= models
MODEL_CFG_KEYS = ('sort_stem', 'sort_dim', 'sort_tab_dim', 'sort_heads', 'keep', 'sort_experts', 'image_size',
                  'axis_backbone', 'exit_stage', 'drop_path', 'attn_queries')


def model_cfg(a): return {k: getattr(a, k) for k in MODEL_CFG_KEYS}


def gn_groups(h): return next(g for g in (8, 4, 2, 1) if h % g == 0)


def param_count(m): return sum(p.numel() for p in m.parameters())


def fix_bn_momentum(model):
    """Some ImageNet ports (e.g. torchvision MNASNet) ship BN momentum ~3e-4: running statistics then never adapt to
    MRI intensities and eval-mode predictions collapse. Normalise every BN to momentum 0.1."""
    n = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and (m.momentum is None or m.momentum < 0.01):
            m.momentum = 0.1
            n += 1
    return n


def has_bn(model): return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


class MHSA(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(B, T, D))


class FFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x): return self.fc2(F.gelu(self.fc1(x)))


class MoEFFN(nn.Module):
    """1 always-on shared expert + E routed experts, top-1 token-choice routing (Switch), output of the chosen
    expert scaled by its gate probability; Switch load-balance loss collected in self.aux."""

    def __init__(self, d, h, E):
        super().__init__()
        self.E = E
        self.shared = FFN(d, h)
        self.experts = nn.ModuleList(FFN(d, h) for _ in range(E))
        self.gate = nn.Linear(d, E, bias=False)
        nn.init.normal_(self.gate.weight, std=0.01)
        self.aux, self.record, self.counts = [], False, None

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        out = self.shared(x2)
        probs = torch.softmax(self.gate(x2).float(), -1)
        top_p, top_i = probs.max(-1)
        for e in range(self.E):
            idx = (top_i == e).nonzero(as_tuple=True)[0]
            if idx.numel():
                val = self.experts[e](x2[idx]) * top_p[idx].unsqueeze(-1).to(out.dtype)
                out = out.index_add(0, idx, val.to(out.dtype))
        cnt = torch.bincount(top_i, minlength=self.E).float()
        self.aux.append(self.E * ((cnt / max(1, top_i.numel())) * probs.mean(0)).sum())
        if self.record:
            c = cnt.detach().cpu().numpy()
            self.counts = c if self.counts is None else self.counts + c
        return out.view(shp)


class Block(nn.Module):
    """Pre-norm transformer block that returns its UPDATE (attention + FFN), so a router can apply it to a subset."""

    def __init__(self, d, heads, ffn):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.ffn = MHSA(d, heads), ffn

    def delta(self, x):
        a = self.attn(self.n1(x))
        return a + self.ffn(self.n2(x + a))


class RecursiveCore(nn.Module):
    """R recursions of ONE shared block (shared=True). Recursion r>0 with keep[r] < 1: a per-recursion linear router
    scores the (non-CLS) tokens, only the top ceil(keep[r] * N) tokens (+ CLS) are processed and attend to each other,
    their update is scaled by sigmoid(score) (gives the router a gradient); all other tokens are carried unchanged.
    The number of updates a token receives is its adaptive depth (Mixture-of-Recursions-style expert-choice routing)."""

    def __init__(self, d, heads, keep, ffn_kind, hidden, E, shared=True, routed=True):
        super().__init__()
        self.keep, self.R, self.shared = list(keep), len(keep), shared
        self.routed = routed and any(k < 1 for k in keep)

        def make():
            if ffn_kind == 'moe':
                return MoEFFN(d, hidden, E)
            if ffn_kind == 'dense_matched':      # same total FFN params as 1 shared + E routed experts
                return FFN(d, hidden * (E + 1))
            return FFN(d, hidden)
        self.blocks = nn.ModuleList([Block(d, heads, make()) for _ in range(1 if shared else self.R)])
        self.step = nn.Parameter(torch.zeros(self.R, d))
        nn.init.trunc_normal_(self.step, std=0.02)
        self.router_of = {}
        routers = []
        if self.routed:
            for r, k in enumerate(self.keep):
                if k < 1:
                    self.router_of[r] = len(routers)
                    routers.append(nn.Linear(d, 1))
        self.routers = nn.ModuleList(routers)
        self.force_all = False   # inference-time intervention: route every token at every recursion
        self.record, self.depth = False, None

    def moe_layers(self): return [m for m in self.modules() if isinstance(m, MoEFFN)]

    def forward(self, x):
        B, T, D = x.shape
        N = T - 1
        for m in self.moe_layers():
            m.aux = []
        depth = torch.ones(B, N, device=x.device) if self.record else None
        for r in range(self.R):
            blk = self.blocks[0 if self.shared else r]
            h = x + self.step[r].to(x.dtype)
            if not self.routed or self.keep[r] >= 1 or self.force_all:
                x = x + blk.delta(h).to(x.dtype)
                if self.record and r > 0:
                    depth += 1
                continue
            k = max(1, min(N, int(math.ceil(self.keep[r] * N))))
            s = self.routers[self.router_of[r]](x[:, 1:]).squeeze(-1).float()
            top_s, idx = s.topk(k, dim=1, sorted=False)
            gi = idx.unsqueeze(-1).expand(-1, -1, D)
            hs = torch.cat([h[:, :1], torch.gather(h[:, 1:], 1, gi)], 1)
            dl = blk.delta(hs)
            w = torch.sigmoid(top_s).unsqueeze(-1)
            cls = x[:, :1] + dl[:, :1].to(x.dtype)
            pt = x[:, 1:].scatter_add(1, gi, (w * dl[:, 1:].float()).to(x.dtype))
            x = torch.cat([cls, pt], 1)
            if self.record:
                depth.scatter_add_(1, idx, torch.ones_like(idx, dtype=depth.dtype))
        if self.record:
            self.depth = depth.detach().cpu().numpy()
        return x

    def aux_loss(self):
        terms = [t for m in self.moe_layers() for t in m.aux]
        return torch.stack(terms).mean() if terms else None


class TokenHead(nn.Module):
    def __init__(self, d, nc, drop=0.1):
        super().__init__()
        self.norm, self.drop, self.fc = nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(2 * d, nc)

    def forward(self, x):
        return self.fc(self.drop(torch.cat([self.norm(x[:, 0]), self.norm(x[:, 1:].mean(1))], -1)))


class TruncatedStem(nn.Module):
    """ImageNet-pretrained timm trunk cut after its stride-16 stage."""

    def __init__(self, key, pretrained):
        super().__init__()
        import timm
        name, nblk, ch = STEMS[key]
        m = timm.create_model(name, pretrained=pretrained)
        self.body = nn.Sequential(m.conv_stem, m.bn1, *m.blocks[:nblk])
        self.out_channels = ch

    def forward(self, x): return self.body(x)


class BilateralSymmetry(nn.Module):
    """Bilateral-Symmetry Contrast (BSC): every feature is compared with its mirror image across the vertical midline
    (|f - flip(f)| = hemispheric asymmetry, (f + flip(f))/2 = symmetric content), mixed by a 1x1 bottleneck and added
    back through a small learned per-channel scale. Axial brain slices are roughly left-right symmetric; atrophy and
    ventricular enlargement change both terms. Assumes the left-right axis is horizontal (true for axial slices)."""

    def __init__(self, c):
        super().__init__()
        h = max(32, (c // 2 + 7) // 8 * 8)
        self.mix = nn.Sequential(nn.Conv2d(2 * c, h, 1, bias=False), nn.GroupNorm(gn_groups(h), h), nn.GELU(),
                                 nn.Conv2d(h, c, 1))
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, x):
        m = torch.flip(x, dims=[3])
        return x + self.gamma.to(x.dtype) * self.mix(torch.cat([(x - m).abs(), 0.5 * (x + m)], 1))


class SORTImage(nn.Module):
    modality = 'image'

    def __init__(self, nc, cfg, variant, pretrained):
        super().__init__()
        self.variant = variant
        self.stem = TruncatedStem(cfg['sort_stem'], pretrained)
        c, D = self.stem.out_channels, cfg['sort_dim']
        self.ordinal = variant != 'SORT-noOrd'
        self.sym = self.core = None
        if variant == 'SORT-StemOnly':
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(c, nc))
            return
        if variant != 'SORT-noSym':
            self.sym = BilateralSymmetry(c)
        self.proj = nn.Conv2d(c, D, 1)
        self.cpe = nn.Conv2d(D, D, 3, padding=1, groups=D)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.core = RecursiveCore(D, cfg['sort_heads'], cfg['keep'], 'dense_matched' if variant == 'SORT-noMoE' else 'moe',
                                  D, cfg['sort_experts'], shared=True, routed=variant != 'SORT-noRoute')
        self.head = TokenHead(D, nc)

    def pretrained_parameters(self): return list(self.stem.parameters())

    def forward(self, x):
        f = self.stem(x)
        if self.core is None:
            return self.head(f)
        if self.sym is not None:
            f = self.sym(f)
        t = self.proj(f)
        t = t + self.cpe(t)
        self.grid = t.shape[-2:]
        t = t.flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(t.shape[0], -1, -1).to(t.dtype), t], 1)
        return self.head(self.core(x))

    def aux_loss(self): return self.core.aux_loss() if self.core is not None else None


class FeatureTokenizer(nn.Module):
    """One token per variable: value * w_j + b_j when measured; a learned per-variable 'not measured' embedding
    otherwise (miss=True). With miss=False the value is median-imputed (0 after robust scaling): the model cannot
    tell 'measured at the median' from 'never measured'."""

    def __init__(self, nf, d, miss=True):
        super().__init__()
        self.w = nn.Parameter(torch.randn(nf, d) / math.sqrt(d))
        self.b = nn.Parameter(torch.randn(nf, d) * 0.02)
        self.miss = nn.Parameter(torch.randn(nf, d) * 0.02) if miss else None

    def forward(self, x, m):
        t = x.unsqueeze(-1) * self.w + self.b
        if self.miss is not None:
            mm = m.unsqueeze(-1)
            t = mm * t + (1 - mm) * self.miss
        return t


class TabTransformer(nn.Module):
    """SORT-Tab (shared recursive routed MoE core) or FT-Transformer baseline (3 separate dense blocks)."""
    modality = 'tab'

    def __init__(self, nc, nf, cfg, variant):
        super().__init__()
        D = cfg['sort_tab_dim']
        self.variant = variant
        ftt = variant == 'FTTransformer'
        self.ordinal = not ftt and variant != 'SORT-noOrd'
        self.tok = FeatureTokenizer(nf, D, miss=not ftt and variant != 'SORT-noMissTok')
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.cls, std=0.02)
        if ftt:
            self.core = RecursiveCore(D, cfg['sort_heads'], [1.0] * len(cfg['keep']), 'dense', 2 * D, 1, shared=False,
                                      routed=False)
        else:
            self.core = RecursiveCore(D, cfg['sort_heads'], cfg['keep'],
                                      'dense_matched' if variant == 'SORT-noMoE' else 'moe', 2 * D, cfg['sort_experts'],
                                      shared=True, routed=variant != 'SORT-noRoute')
        self.head = TokenHead(D, nc)

    def pretrained_parameters(self): return []

    def forward(self, x, m):
        t = self.tok(x, m)
        return self.head(self.core(torch.cat([self.cls.expand(t.shape[0], -1, -1), t], 1)))

    def aux_loss(self): return self.core.aux_loss()


class TabMLP(nn.Module):
    modality = 'tab'
    ordinal = False

    def __init__(self, nc, nf):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * nf, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(256, nc))

    def pretrained_parameters(self): return []

    def forward(self, x, m): return self.net(torch.cat([x, m], -1))

    def aux_loss(self): return None


class ImageBaseline(nn.Module):
    modality = 'image'
    ordinal = False

    def __init__(self, name, nc, pretrained):
        super().__init__()
        self.name = name
        if name == 'SqueezeNet_1.1':
            import torchvision.models as tvm
            m = tvm.squeezenet1_1(weights=tvm.SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None)
            m.classifier[1] = nn.Conv2d(512, nc, 1)
            self.net, self._new = m, list(m.classifier.parameters())
        else:
            import timm
            m = timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=nc, drop_rate=0.2)
            self.net, self._new = m, list(m.get_classifier().parameters())

    def pretrained_parameters(self):
        new = {id(p) for p in self._new}
        return [p for p in self.parameters() if id(p) not in new]

    def forward(self, x): return self.net(x)

    def aux_loss(self): return None


class SAPHead(nn.Module):
    """Symmetry-aware Attention-Pooling exit head.
    out = Linear(Dropout(GAP(f)))                                      <- exactly the baseline classifier
        + Linear0(Dropout([attention-pooled tokens of K queries]))     <- Linear0 is ZERO-initialised
    attention logits(k, h, w) = <q_k, g(h, w)> / sqrt(d) + beta_k * asym(h, w),
    g = SiLU(BN(1x1 conv f)), asym(h, w) = mean_c |g(c, h, w) - g(c, h, W-1-w)| (left-right asymmetry), beta_k init 0.
    With attn=False only the GAP branch exists (ablation)."""

    def __init__(self, c, nc, d, K=4, drop=0.2, attn=True):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.fc_gap = nn.Linear(c, nc)
        self.attn = attn
        if attn:
            self.proj = nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU())
            self.q = nn.Parameter(torch.randn(K, d) * 0.02)
            self.beta = nn.Parameter(torch.zeros(K))
            self.fc_att = nn.Linear(K * d, nc)
            nn.init.zeros_(self.fc_att.weight)
            nn.init.zeros_(self.fc_att.bias)
        self.record, self.last_attn = False, None

    def forward(self, f):
        out = self.fc_gap(self.drop(f.mean((2, 3))))
        if not self.attn:
            return out
        g = self.proj(f)
        B, d, H, W = g.shape
        asym = (g - torch.flip(g, dims=[3])).abs().mean(1).flatten(1).float()          # [B, HW]
        gt = g.flatten(2).float()                                                       # [B, d, HW]
        logit = torch.einsum('kd,bdn->bkn', self.q.float(), gt) / math.sqrt(d) + self.beta.float()[None, :, None] * asym[:, None]
        w = torch.softmax(logit, -1)
        if self.record:
            self.last_attn = w.mean(1).reshape(B, H, W).detach().cpu().numpy()
        pooled = torch.einsum('bkn,bdn->bkd', w, gt).flatten(1)
        return out + self.fc_att(self.drop(pooled.to(out.dtype)))


class AXISNet(nn.Module):
    """Full ImageNet EfficientNet (same weights as the baseline) + two SAP exits (stride 16 and final).
    Training: both exits supervised; the final exit distils into the early one. Inference: full depth (final exit or the
    mean of both, chosen on validation) or confidence-based early exit (batch size 1, exit_tau set)."""
    modality = 'image'
    ordinal = False

    def __init__(self, nc, cfg, variant, pretrained):
        super().__init__()
        import timm
        self.variant = variant
        m = timm.create_model(cfg.get('axis_backbone', 'efficientnet_b0.ra_in1k'), pretrained=pretrained, num_classes=0,
                              global_pool='', drop_path_rate=cfg.get('drop_path', 0.1))
        self.stem = nn.Sequential(m.conv_stem, m.bn1)
        self.blocks = m.blocks
        self.tail = nn.Sequential(m.conv_head, m.bn2)
        self.k = int(cfg.get('exit_stage', 4))
        if not 0 <= self.k < len(self.blocks) - 1:
            raise ValueError(f'exit_stage must be in [0, {len(self.blocks) - 2}]')
        attn = variant not in ('AXIS-noAttn', 'B0-recipe')
        K = int(cfg.get('attn_queries', 4))
        self.multi_exit = variant not in ('AXIS-noSD', 'B0-recipe')
        with torch.no_grad():
            was = m.training
            m.eval()
            f = self.stem(torch.zeros(1, 3, 64, 64))
            for b in self.blocks[:self.k + 1]:
                f = b(f)
            c1 = f.shape[1]
            m.train(was)
        c2 = m.num_features
        self.h1 = SAPHead(c1, nc, 128, K, attn=attn) if self.multi_exit else None
        self.h2 = SAPHead(c2, nc, 256, K, attn=attn)
        self.exit_tau, self.combine = None, 'final'
        self._exits, self.exited = None, None

    def pretrained_parameters(self):
        return list(self.stem.parameters()) + list(self.blocks.parameters()) + list(self.tail.parameters())

    def forward(self, x):
        f = self.stem(x)
        for b in self.blocks[:self.k + 1]:
            f = b(f)
        l1 = self.h1(f) if self.h1 is not None else None
        if l1 is not None and not self.training and self.exit_tau is not None and x.shape[0] == 1:
            if float(torch.softmax(l1.float(), -1).max()) >= self.exit_tau:
                self.exited = True
                return l1
        self.exited = False
        for b in self.blocks[self.k + 1:]:
            f = b(f)
        l2 = self.h2(self.tail(f))
        self._exits = (l1, l2)
        if l1 is not None and not self.training and self.combine == 'mean':
            return torch.log((torch.softmax(l1.float(), -1) + torch.softmax(l2.float(), -1)) / 2 + 1e-12)
        return l2

    def exit_loss(self, y, weight, ls, a):
        """Early-exit CE + self-distillation KL(final || early) at temperature T (teacher detached)."""
        l1, l2 = self._exits
        if l1 is None:
            return None
        loss = a.exit_weight * F.cross_entropy(l1.float(), y, weight=weight, label_smoothing=ls)
        if a.kd_weight > 0:
            T = a.kd_temp
            loss = loss + a.kd_weight * T * T * F.kl_div(F.log_softmax(l1.float() / T, -1),
                                                         F.softmax(l2.detach().float() / T, -1), reduction='batchmean')
        return loss

    def aux_loss(self): return None


def build_model(task, name, cfg, meta, pretrained=True):
    configure_task(task, meta.get('merge', False))
    if task == 'mri' and is_axis(name):
        m = AXISNet(NC, cfg, name, pretrained)
    elif task == 'mri':
        m = SORTImage(NC, cfg, name, pretrained) if is_sort(name) else ImageBaseline(name, NC, pretrained)
    elif name == 'MLP':
        m = TabMLP(NC, meta['n_features'])
    else:
        m = TabTransformer(NC, meta['n_features'], cfg, name)
    m.bn_fixed = fix_bn_momentum(m)
    return m


def expert_param_count(model):
    """Parameters of ONE routed expert (for active-parameter accounting: each token uses shared + 1 routed)."""
    for m in model.modules():
        if isinstance(m, MoEFFN):
            return param_count(m.experts[0]), m.E, sum(1 for x in model.modules() if isinstance(x, MoEFFN))
    return 0, 0, 0


def active_params(model):
    ep, E, n = expert_param_count(model)
    return param_count(model) - n * (E - 1) * ep


def count_flops(model, example):
    """FLOPs of one forward pass at batch 1 (what actually executes, i.e. after routing)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        m = copy.deepcopy(model).cpu().eval()
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            m(*example)
        return float(fc.get_total_flops())
    except Exception as e:  # noqa: BLE001
        log(f'  FLOP count failed: {e}')
        return float('nan')


# ============================================================================= metrics
def confusion_np(y, pred):
    return np.bincount(np.asarray(y) * NC + np.asarray(pred), minlength=NC * NC).reshape(NC, NC).astype(np.float64)


def class_keys():
    ks = []
    for c in CLASSES:
        s = short_cls(c)
        ks += [f'P|{s}', f'R|{s}', f'S|{s}', f'F1|{s}', f'OA|{s}']
    return ks


SCALAR_KEYS = ('f1', 'acc', 'bacc', 'wf1', 'mcc', 'kappa', 'qwk', 'sens', 'spec', 'mprec', 'mspec')
METRIC_NAME = {'f1': 'Macro-F1', 'acc': 'Accuracy', 'bacc': 'Balanced accuracy', 'wf1': 'Weighted F1', 'mcc': 'MCC',
               'kappa': "Cohen's kappa", 'qwk': 'Quadratic-weighted kappa', 'sens': 'Screening sensitivity',
               'spec': 'Screening specificity', 'mprec': 'Macro precision', 'mspec': 'Macro specificity'}


def cm_metrics(cm):
    """All count-based metrics from confusion matrices [..., K, K] (rows = truth). Macro averages use the classes
    present in the truth (needed for bootstrap resamples and external sets that lack a class)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    t, p = cm.sum(-1), cm.sum(-2)
    n = t.sum(-1)
    nk = n[..., None]
    present = t > 0
    npres = np.maximum(present.sum(-1), 1)
    with np.errstate(all='ignore'):
        prec = np.where(p > 0, tp / np.where(p > 0, p, 1), 0.0)
        rec = np.where(t > 0, tp / np.where(t > 0, t, 1), np.nan)
        f1 = np.where(t + p > 0, 2 * tp / np.where(t + p > 0, t + p, 1), 0.0)
        neg = nk - t
        spec = np.where(neg > 0, (nk - t - p + tp) / np.where(neg > 0, neg, 1), np.nan)
        oacc = (nk - t - p + 2 * tp) / nk
        acc = tp.sum(-1) / n
        sum_pt = (p * t).sum(-1)
        mcc_den = np.sqrt((n ** 2 - (p ** 2).sum(-1)) * (n ** 2 - (t ** 2).sum(-1)))
        mcc = np.where(mcc_den > 0, (tp.sum(-1) * n - sum_pt) / np.where(mcc_den > 0, mcc_den, 1), 0.0)
        pe = sum_pt / n ** 2
        kappa = np.where(pe < 1, (acc - pe) / (1 - pe), np.nan)
        order = np.argsort(ORD_RANK)
        c = cm[..., order, :][..., :, order]
        o = c / nk[..., None]
        e = (c.sum(-1) / nk)[..., :, None] * (c.sum(-2) / nk)[..., None, :]
        i = np.arange(cm.shape[-1])
        w = (i[:, None] - i[None, :]) ** 2.0
        den = (w * e).sum((-2, -1))
        qwk = np.where(den > 0, 1 - (w * o).sum((-2, -1)) / np.where(den > 0, den, 1), np.nan)
        pos = np.arange(cm.shape[-1]) != NORMAL_IDX
        npos = t[..., pos].sum(-1)
        sens = np.where(npos > 0, cm[..., pos, :][..., :, pos].sum((-2, -1)) / np.where(npos > 0, npos, 1), np.nan)
        nneg = t[..., NORMAL_IDX]
        sspec = np.where(nneg > 0, cm[..., NORMAL_IDX, NORMAL_IDX] / np.where(nneg > 0, nneg, 1), np.nan)
    out = {'f1': (f1 * present).sum(-1) / npres, 'acc': acc,
           'bacc': np.nansum(np.where(present, rec, 0.0), -1) / npres,
           'wf1': (f1 * t).sum(-1) / n, 'mcc': mcc, 'kappa': kappa, 'qwk': qwk, 'sens': sens, 'spec': sspec,
           'mprec': (prec * present).sum(-1) / npres,
           'mspec': np.nansum(np.where(present, spec, 0.0), -1) / npres}
    for k, cname in enumerate(CLASSES):
        s = short_cls(cname)
        out[f'P|{s}'], out[f'R|{s}'], out[f'S|{s}'] = prec[..., k], rec[..., k], spec[..., k]
        out[f'F1|{s}'], out[f'OA|{s}'] = f1[..., k], oacc[..., k]
    return out


def ece_score(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def score(y, p):
    """Point metrics of one prediction set: count metrics (cm_metrics) + probability metrics."""
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(1, keepdims=True)
    cm = confusion_np(y, p.argmax(1))
    m = {k: float(v) for k, v in cm_metrics(cm).items()}
    auc = []
    for c in range(NC):
        pos = y == c
        v = float(roc_auc_score(pos, p[:, c])) if pos.any() and not pos.all() else float('nan')
        m[f'AUC|{short_cls(CLASSES[c])}'] = v
        auc.append(v)
    m['auroc'] = float(np.nanmean(auc)) if np.isfinite(auc).any() else float('nan')
    pos = y != NORMAL_IDX
    m['screen_auroc'] = float(roc_auc_score(pos, 1 - p[:, NORMAL_IDX])) if pos.any() and not pos.all() else float('nan')
    m['brier'] = float(((p - np.eye(NC)[y]) ** 2).sum(1).mean())
    m['nll'] = float(-np.log(p[np.arange(len(y)), y]).mean())
    m['ece'] = ece_score(y, p)
    m['gross'] = float((np.abs(ORD_RANK[y] - ORD_RANK[p.argmax(1)]) >= 2).mean())
    return m, cm


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    adj = np.full(p.shape, np.nan)
    ok = np.nonzero(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def sign_flip_p(d, n_random=20000, seed=0):
    d = np.asarray(d, dtype=float)
    n = len(d)
    obs = abs(d.mean())
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_random, n))
    return float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12))


def mcnemar(correct_a, correct_b):
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    return b, c, (float(sps.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0)


class Stats:
    """Models evaluated on ONE fixed test set with S training seeds each.
    Hierarchical bootstrap: resample test GROUPS (patients / visual clusters) and, independently, the SEEDS; a model's
    metric is the seed-mean on the resampled test set -> the CI covers test sampling AND training randomness.
    Vectorised: per-group confusion counts x bootstrap multiplicities. Paired comparisons use the same resamples."""

    def __init__(self, y, groups, preds, n_boot, seed):
        self.keys = list(preds)
        self.k = {m: i for i, m in enumerate(self.keys)}
        self.y = np.asarray(y, dtype=np.int64)
        self.P = {m: np.asarray(v, dtype=np.int64) for m, v in preds.items()}
        self.S = next(iter(self.P.values())).shape[0]
        K, S = len(self.keys), self.S
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        G = int(inv.max()) + 1
        self.G = G
        gc = np.zeros((K, S, G, NC * NC))
        for i, m in enumerate(self.keys):
            assert self.P[m].shape == (S, len(self.y)), f'prediction shape mismatch for {m}'
            for s in range(S):
                np.add.at(gc[i, s], (inv, self.y * NC + self.P[m][s]), 1.0)
        obs = cm_metrics(gc.sum(2).reshape(K, S, NC, NC))
        gcm = gc.transpose(2, 0, 1, 3).reshape(G, K * S * NC * NC)
        self.metrics = list(obs)
        self.obs = obs                                           # metric -> [K, S]
        rng = np.random.default_rng(seed)
        boot = {m: np.empty((n_boot, K, S)) for m in self.metrics}
        for lo in range(0, n_boot, 250):
            hi = min(n_boot, lo + 250)
            nb = hi - lo
            draws = rng.integers(0, G, size=(nb, G)) + (np.arange(nb) * G)[:, None]
            mult = np.bincount(draws.ravel(), minlength=nb * G).reshape(nb, G).astype(np.float64)
            cmb = (mult @ gcm).reshape(nb, K, S, NC, NC)
            for m, v in cm_metrics(cmb).items():
                boot[m][lo:hi] = v
        sidx = rng.integers(0, S, size=(n_boot, S))[:, None, :]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            self.H = {m: np.nanmean(np.take_along_axis(boot[m], np.broadcast_to(sidx, (n_boot, K, S)), axis=2), axis=2)
                      for m in self.metrics}                    # metric -> [n_boot, K]

    def ci(self, key, metric='f1'):
        """(mean over seeds, hierarchical 95% CI low, high, sd over seeds)."""
        i = self.k[key]
        v = self.obs[metric][i]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            lo, hi = np.nanpercentile(self.H[metric][:, i], [2.5, 97.5])
            return (float(np.nanmean(v)), float(lo), float(hi),
                    float(np.nanstd(v, ddof=1)) if self.S > 1 else float('nan'))

    def compare(self, a, b, metric='f1'):
        ia, ib = self.k[a], self.k[b]
        d = self.obs[metric][ia] - self.obs[metric][ib]
        dh = self.H[metric][:, ia] - self.H[metric][:, ib]
        S = self.S
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            lo, hi = np.nanpercentile(dh, [2.5, 97.5])
        nan = float('nan')
        out = {'A': a, 'B': b, 'Metric': metric, 'S': S, 'mean_diff': float(np.nanmean(d)), 'hier_lo': float(lo),
               'hier_hi': float(hi), 'seed_wins': int((d > 0).sum()), 'seed_ties': int((d == 0).sum()),
               'sd_diff': float(np.nanstd(d, ddof=1)) if S > 1 else nan, 't_p': nan, 'dz': nan, 'perm_p': nan,
               'mcnemar_p': nan}
        if S >= 2 and np.isfinite(d).all():
            sd = out['sd_diff']
            if sd > 0:
                se = sd / math.sqrt(S)
                out.update(t_p=float(2 * sps.t.sf(abs(d.mean() / se), S - 1)), dz=float(d.mean() / sd))
            else:
                out.update(t_p=1.0 if d.mean() == 0 else 0.0)
            out['perm_p'] = sign_flip_p(d)
        else:
            out['mcnemar_p'] = mcnemar(self.P[a][0] == self.y, self.P[b][0] == self.y)[2]
        out['p_method'] = 'paired t over seeds' if S >= 3 else 'sign-flip permutation' if S == 2 else 'exact McNemar'
        out['p_primary'] = out['t_p'] if S >= 3 else out['perm_p'] if S == 2 else out['mcnemar_p']
        return out


def classify_effect(c):
    """'reliable' = hierarchical CI excludes 0 AND Holm-adjusted p < 0.05; 'suggestive' = CI excludes 0 only."""
    excl = c['hier_lo'] > 0 or c['hier_hi'] < 0
    ph = c.get('p_holm', float('nan'))
    if excl and np.isfinite(ph) and ph < 0.05:
        return 'reliable'
    return 'suggestive' if excl else 'unresolved'


NEMENYI_Q05 = {2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
               12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}


def friedman(scores):
    """scores: {model: [S]} (higher = better). Friedman chi-square over seeds as blocks, mean ranks (1 = best) and
    the Nemenyi critical difference at alpha = 0.05."""
    names = list(scores)
    M = np.array([scores[n] for n in names], dtype=float).T          # [S, K]
    S, K = M.shape
    ranks = np.vstack([sps.rankdata(-row) for row in M])
    out = {'models': names, 'mean_rank': ranks.mean(0).tolist(), 'S': S, 'K': K, 'chi2': float('nan'),
           'p': float('nan'), 'cd': float('nan')}
    if K >= 3 and S >= 2:
        try:
            r = sps.friedmanchisquare(*[M[:, j] for j in range(K)])
            out.update(chi2=float(r.statistic), p=float(r.pvalue))
        except ValueError:
            pass
    if K in NEMENYI_Q05:
        out['cd'] = NEMENYI_Q05[K] * math.sqrt(K * (K + 1) / (6.0 * S))
    return out


# ============================================================================= training
def seed_all(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic


def cpu_name():
    try:
        with open('/proc/cpuinfo') as fh:
            for line in fh:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown CPU'


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _json_default(o):
    if hasattr(o, 'item'):
        return o.item()
    if hasattr(o, 'tolist'):
        return o.tolist()
    return str(o)


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, default=_json_default))
    os.replace(tmp, path)


def gpu_augment(x, gen, deg=8.0, trans=0.025, scale=0.03, bright=0.06, contrast=0.10):
    """Per-sample random affine + brightness/contrast jitter on the device. NO flips (brain laterality)."""
    B, dev = x.shape[0], x.device

    def U(lo, hi): return torch.rand(B, device=dev, generator=gen) * (hi - lo) + lo
    ang = U(-deg, deg) * (math.pi / 180.0)
    sc = U(1.0 - scale, 1.0 + scale)
    tx, ty = U(-trans, trans) * 2.0, U(-trans, trans) * 2.0
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos / sc, -sin / sc, tx], 1), torch.stack([sin / sc, cos / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    x = (x * U(1.0 - bright, 1.0 + bright).view(B, 1, 1, 1)).clamp_(0, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * U(1.0 - contrast, 1.0 + contrast).view(B, 1, 1, 1) + m).clamp_(0, 1)


class ImageFeed:
    """GPU-resident uint8 images; batches are normalised (and augmented) on the device."""

    def __init__(self, data, device, cl):
        self.device, self.cl = device, cl
        self.x = torch.from_numpy(np.ascontiguousarray(data.img)).unsqueeze(1).to(device)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.inv_std = (1.0 / torch.tensor(STD, device=device)).view(1, 3, 1, 1)

    def batch(self, idx, train=False, gen=None, aug=True):
        x = self.x[idx].float().div_(255.0)
        if train and aug:
            x = gpu_augment(x, gen)
        x = (x.expand(-1, 3, -1, -1) - self.mean) * self.inv_std
        return (x.contiguous(memory_format=torch.channels_last) if self.cl else x.contiguous(),)


def robust_scaler(X, tr):
    """Median / IQR scaling fitted on TRAINING rows only (NaN-aware)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        med = np.nanmedian(X[tr], axis=0)
        q75, q25 = np.nanpercentile(X[tr], [75, 25], axis=0)
        sd = np.nanstd(X[tr], axis=0)
    scale = (q75 - q25) / 1.349
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0))
    med = np.where(np.isfinite(med), med, 0.0)
    return med.astype(np.float32), scale.astype(np.float32)


def tab_arrays(X, med, scale, clip=8.0):
    mask = np.isfinite(X).astype(np.float32)
    z = np.clip(np.nan_to_num((X - med) / scale, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip).astype(np.float32)
    return z * mask, mask


class TabFeed:
    def __init__(self, z, mask, device, feat_drop):
        self.x = torch.from_numpy(z).to(device)
        self.m = torch.from_numpy(mask).to(device)
        self.p = feat_drop

    def batch(self, idx, train=False, gen=None, aug=True):
        x, m = self.x[idx], self.m[idx]
        if train and aug and self.p > 0:
            keep = (torch.rand(m.shape, device=m.device, generator=gen) >= self.p).float()
            m = m * keep
            x = x * m
        return x, m


def class_weights(labels, a):
    counts = np.bincount(labels, minlength=NC)
    if counts.min() == 0:
        raise RuntimeError('Training split is missing a class')
    if a.loss != 'effective':
        return counts, np.ones(NC)
    raw = (1 - a.effective_beta) / (1 - np.power(a.effective_beta, counts))
    w = np.clip(raw / raw.min(), 1.0, a.max_weight_ratio)
    return counts, w / w.mean()


def ordinal_cost(logits, y):
    """Expected squared stage distance under the predicted distribution (ranks scaled to [0, 1])."""
    r = torch.as_tensor(ORD_RANK, dtype=torch.float32, device=logits.device) / max(1, NC - 1)
    p = torch.softmax(logits.float(), -1)
    return (p * (r.unsqueeze(0) - r[y].unsqueeze(1)) ** 2).sum(1).mean()


class ModelEMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.m.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)
        for e, b in zip(self.m.buffers(), model.buffers()):
            e.copy_(b)


def make_optimizer(model, lr, mult, wd, device):
    pre = {id(p) for p in model.pretrained_parameters()}
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decay = p.ndim > 1 and not n.endswith(('cls', '.step', 'tok.w', 'tok.b', 'tok.miss', 'gamma', '.q', '.beta'))
        key = (id(p) in pre, decay)
        groups.setdefault(key, []).append(p)
    pg = [{'params': ps, 'lr': lr * (mult if k[0] else 1.0), 'weight_decay': wd if k[1] else 0.0}
          for k, ps in groups.items()]
    for g in pg:
        g['base_lr'] = g['lr']
    if device.type == 'cuda':
        try:
            return torch.optim.AdamW(pg, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(pg)


@torch.inference_mode()
def predict(model, feed, idx, device, amp, bs, record=False):
    model.eval()
    core = getattr(model, 'core', None)
    if record and core is not None:
        core.record = True
        for m in core.moe_layers():
            m.record, m.counts = True, None
    idx_t = torch.as_tensor(np.asarray(idx), device=device)
    outs, depth = [], []
    try:
        for s in range(0, len(idx_t), bs):
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(*feed.batch(idx_t[s:s + bs]))
            outs.append(torch.softmax(logits.float(), 1))
            if record and core is not None:
                depth.append(core.depth)
        counts = None
        if record and core is not None:
            cs = [m.counts for m in core.moe_layers() if m.counts is not None]
            counts = np.sum(cs, axis=0) if cs else None
    finally:
        if core is not None:
            core.record = False
            for m in core.moe_layers():
                m.record = False
    p = torch.cat(outs).cpu().numpy()
    return (p, np.concatenate(depth) if depth else None, counts) if record else p


def macro_f1(y, p): return float(cm_metrics(confusion_np(y, p.argmax(1)))['f1'])


def nll(y, p): return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


_FP_COMMON = ('split_seed', 'val_frac', 'loss', 'effective_beta', 'max_weight_ratio', 'merge_moderate',
              'no_pretrained')
_FP_IMG = ('epochs', 'patience', 'batch_size', 'lr', 'backbone_lr_mult', 'weight_decay', 'warmup_epochs', 'ema',
           'no_augmentation', 'image_size', 'sort_stem', 'sort_dim', 'sort_heads', 'keep', 'sort_experts',
           'sort_ord_weight', 'sort_balance', 'axis_backbone', 'exit_stage', 'drop_path', 'label_smoothing', 'sam_rho',
           'exit_weight', 'kd_weight', 'kd_temp', 'attn_queries')
_FP_TAB = ('tab_epochs', 'tab_patience', 'tab_batch_size', 'tab_lr', 'weight_decay', 'warmup_epochs', 'ema',
           'feature_dropout', 'sort_tab_dim', 'sort_heads', 'keep', 'sort_experts', 'sort_ord_weight', 'sort_balance',
           'tad_min_coverage', 'tad_max_features', 'tad_baseline_only')


def job_paths(out, task, name, seed):
    tag = f'{name}_seed{seed}'
    d = out / task
    return tag, d / 'runs' / f'{tag}.json', d / 'checkpoints' / f'{tag}.pt'


def job_fingerprint(a, task, name, seed, data, parts):
    keys = _FP_COMMON + (_FP_IMG if task == 'mri' else _FP_TAB)
    blob = json.dumps({'task': task, 'name': name, 'seed': seed, 'cfg': {k: getattr(a, k) for k in keys},
                       'digest': digest(data), **{k: parts[k].tolist() for k in ('train', 'val', 'test')}},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def load_finished(a, out, task, name, seed, data, splits, ext_fp=None):
    _, jp, _ = job_paths(out, task, name, seed)
    if not jp.exists():
        return None
    try:
        res = json.loads(jp.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if res.get('fingerprint') != job_fingerprint(a, task, name, seed, data, splits[seed]):
        return None
    if ext_fp is not None and (res.get('ext') or {}).get('fp') != ext_fp:
        return None
    return res


class Ctx:
    """Per-process context: device + per-task data cached on the device."""

    def __init__(self, a, out, device):
        self.a, self.out, self.device = a, out, device
        self.amp = device.type == 'cuda' and not a.no_amp
        self.device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else cpu_name()
        self.cache = {}

    def task(self, task):
        if task not in self.cache:
            data, splits, ext = load_task(self.out, task, self.a)
            entry = {'data': data, 'splits': splits, 'ext': ext, 'ext_fp': digest(ext) if ext is not None else None}
            if task == 'mri':
                cl = self.device.type == 'cuda'
                entry['feed'] = ImageFeed(data, self.device, cl)
                entry['ext_feed'] = ImageFeed(ext, self.device, cl) if ext is not None else None
                entry['cl'] = cl
            self.cache = {task: entry}          # keep one task resident (GPU memory)
        configure_task(task, self.a.merge_moderate)
        return self.cache[task]


def meta_of(task, data, a):
    return {'n_features': int(data.X.shape[1]) if task != 'mri' else 0, 'merge': bool(a.merge_moderate)}


def bn_health(model, feed, idx, device, amp, bs, y):
    """Val macro-F1 when BatchNorm uses BATCH statistics instead of running statistics. A large gap to the normal
    (eval) F1 means the running statistics are broken (the failure mode of some BN models in earlier runs)."""
    if not has_bn(model):
        return None
    m = copy.deepcopy(model)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.train()
            mod.momentum = 0.0
    idx_t = torch.as_tensor(np.asarray(idx), device=device)
    outs = []
    with torch.inference_mode():
        for s in range(0, len(idx_t), bs):
            with torch.autocast(device_type=device.type, enabled=amp):
                outs.append(torch.softmax(m(*feed.batch(idx_t[s:s + bs])).float(), 1))
    del m
    return macro_f1(y, torch.cat(outs).cpu().numpy())


@torch.inference_mode()
def predict_exits(model, feed, idx, device, amp, bs):
    """Probabilities of BOTH exits of an AXIS model (+ the final exit's attention map per sample, if any)."""
    model.eval()
    rec = getattr(model.h2, 'attn', False)
    model.h2.record = rec
    idx_t = torch.as_tensor(np.asarray(idx), device=device)
    p1, p2, att = [], [], []
    old = model.combine, model.exit_tau
    model.combine, model.exit_tau = 'final', None
    try:
        for s in range(0, len(idx_t), bs):
            with torch.autocast(device_type=device.type, enabled=amp):
                model(*feed.batch(idx_t[s:s + bs]))
            l1, l2 = model._exits
            p2.append(torch.softmax(l2.float(), 1))
            p1.append(torch.softmax((l1 if l1 is not None else l2).float(), 1))
            if rec:
                att.append(model.h2.last_attn)
    finally:
        model.combine, model.exit_tau = old
        model.h2.record = False
    return torch.cat(p1).cpu().numpy(), torch.cat(p2).cpu().numpy(), (np.concatenate(att) if att else None)


def calibrate_exits(model, feed, va, yv, device, amp, bs):
    """VALIDATION only: (1) full-depth rule = final exit, or the mean of both exits if that has higher val macro-F1;
    (2) early-exit threshold tau = the smallest confidence at which exiting at stride 16 loses NO validation accuracy
    and NO validation macro-F1 against the full-depth rule (1.01 = never exit)."""
    p1, p2, _ = predict_exits(model, feed, va, device, amp, bs)
    pm = (p1 + p2) / 2
    f_final, f_mean = macro_f1(yv, p2), macro_f1(yv, pm)
    combine = 'mean' if f_mean > f_final + 1e-9 else 'final'
    pf = pm if combine == 'mean' else p2
    f_full, a_full = macro_f1(yv, pf), float((pf.argmax(1) == yv).mean())
    tau, frac = 1.01, 0.0
    for t in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999):
        use = p1.max(1) >= t
        pol = np.where(use[:, None], p1, pf)
        if macro_f1(yv, pol) >= f_full - 1e-12 and float((pol.argmax(1) == yv).mean()) >= a_full - 1e-12:
            tau, frac = t, float(use.mean())
            break
    return {'combine': combine, 'tau': tau, 'val_exit_frac': frac, 'val_f1_final': f_final, 'val_f1_mean': f_mean}


@torch.inference_mode()
def predict_tta(model, feed, idx, device, amp, bs, shifts=((0, 0), (4, 0), (-4, 0), (0, 4), (0, -4))):
    """Secondary evaluation: mean probability over 5 small translations (no flips). Not used for any selection."""
    model.eval()
    idx_t = torch.as_tensor(np.asarray(idx), device=device)
    out = []
    for s in range(0, len(idx_t), bs):
        acc = 0
        for dx, dy in shifts:
            x = feed.batch(idx_t[s:s + bs])[0]
            if dx or dy:
                x = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
            with torch.autocast(device_type=device.type, enabled=amp):
                acc = acc + torch.softmax(model(x).float(), 1)
        out.append(acc / len(shifts))
    return torch.cat(out).cpu().numpy()


def sam_perturb_and_reforward(model, opt, scaler, rho, forward_loss):
    """Sharpness-Aware Minimisation with AMP: gradients of the first pass are already in .grad (scaled by the
    GradScaler). Move the weights to w + rho * g/||g|| (g unscaled), recompute the loss there with BatchNorm running
    statistics frozen, back-propagate (that gradient is what the optimiser uses), then restore w. A non-finite first
    gradient (fp16 overflow) skips the perturbation; the scaler then handles that step as usual."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return
    inv = 1.0 / float(scaler.get_scale()) if scaler.is_enabled() else 1.0
    with torch.no_grad():
        gnorm = torch.norm(torch.stack([(p.grad.float() * inv).norm(2) for p in params]), 2)
        ok = bool(torch.isfinite(gnorm)) and float(gnorm) > 0
        saved = []
        if ok:
            k = rho / (float(gnorm) + 1e-12)
            for p in params:
                saved.append((p, p.detach().clone()))
                p.add_((p.grad.float() * (inv * k)).to(p.dtype))
    opt.zero_grad(set_to_none=True)
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    mom = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        scaler.scale(forward_loss()).backward()
    finally:
        for m, v in zip(bns, mom):
            m.momentum = v
        with torch.no_grad():
            for p, w0 in saved:
                p.copy_(w0)          # exact restore (w + e - e is not exact in floating point)


def routing_overlap(depth, y, R, pairs=4000):
    """How input-specific is the token routing? Jaccard overlap of the token sets that received ALL R recursions,
    for random pairs of test inputs (1.0 = the same tokens for every input, i.e. static / positional routing).
    The keep fractions are fixed, so the mean depth is identical for every input; only WHICH tokens go deep varies."""
    deep = depth >= R - 1e-6
    n = len(deep)
    if n < 3:
        return {}
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, n, pairs), rng.integers(0, n, pairs)
    ok = i != j
    i, j = i[ok], j[ok]
    jac = (deep[i] & deep[j]).sum(1) / np.maximum((deep[i] | deep[j]).sum(1), 1)
    k = float(deep.mean())
    same = y[i] == y[j]
    return {'route_jaccard': float(jac.mean()), 'route_jaccard_random': k / (2 - k) if k < 2 else float('nan'),
            'route_jaccard_within_class': float(jac[same].mean()) if same.any() else float('nan'),
            'route_jaccard_between_class': float(jac[~same].mean()) if (~same).any() else float('nan')}


def train_torch(ctx, task, name, seed):
    a, device, out = ctx.a, ctx.device, ctx.out
    T = ctx.task(task)
    data, parts = T['data'], T['splits'][seed]
    tr, va, te = parts['train'], parts['val'], parts['test']
    tag, jpath, ckpt = job_paths(out, task, name, seed)
    img = task == 'mri'
    seed_all(seed, a.deterministic)
    if img:
        feed = T['feed']
        feed.cl = T['cl'] and name != 'TinyViT_5M'     # channels_last only for convolution-only graphs
        epochs, patience, bs, lr = a.epochs, a.patience, a.batch_size, a.lr
    else:
        med, scale = robust_scaler(data.X, tr)
        z, mask = tab_arrays(data.X, med, scale)
        feed = TabFeed(z, mask, device, a.feature_dropout)
        epochs, patience, bs, lr = a.tab_epochs, a.tab_patience, a.tab_batch_size, a.tab_lr
    counts, w = class_weights(data.label[tr], a)
    meta = meta_of(task, data, a)
    model = build_model(task, name, model_cfg(a), meta, pretrained=not a.no_pretrained).to(device)
    if img and feed.cl:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, a.ema) if a.ema > 0 else None
    opt = make_optimizer(model, lr, a.backbone_lr_mult if img else 1.0, a.weight_decay, device)
    bs = min(bs, len(tr))
    steps = max(1, len(tr) // bs)
    total, warm = epochs * steps, int(a.warmup_epochs * steps)

    def lr_at(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    scaler = torch.amp.GradScaler('cuda', enabled=ctx.amp)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    tr_t = torch.as_tensor(tr, device=device)
    y_all = torch.as_tensor(data.label, device=device)
    wt = torch.tensor(w, dtype=torch.float32, device=device)
    yv = data.label[va]
    best, best_key, best_ep, stale, hist, step, t0 = None, None, 0, 0, [], 0, time.perf_counter()
    ord_w = a.sort_ord_weight if getattr(model, 'ordinal', False) else 0.0
    axis = img and is_axis(name)
    ls = a.label_smoothing if axis else 0.0
    use_sam = axis and a.sam_rho > 0 and name != 'AXIS-noSAM'
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr), device=device, generator=gen)
        tot = torch.zeros((), device=device)
        t_ep = time.perf_counter()
        for s in range(steps):
            bi = tr_t[perm[s * bs:(s + 1) * bs]]
            inputs = feed.batch(bi, train=True, gen=gen, aug=not a.no_augmentation)
            y = y_all[bi]
            for g in opt.param_groups:
                g['lr'] = g['base_lr'] * lr_at(step)
            opt.zero_grad(set_to_none=True)

            def forward_loss(model=model, inputs=inputs, y=y):
                with torch.autocast(device_type=device.type, enabled=ctx.amp):
                    logits = model(*inputs)
                loss = F.cross_entropy(logits.float(), y, weight=wt, label_smoothing=ls)
                if ord_w > 0:
                    loss = loss + ord_w * ordinal_cost(logits, y)
                aux = model.aux_loss()
                if aux is not None and a.sort_balance > 0:
                    loss = loss + a.sort_balance * aux.float()
                if hasattr(model, 'exit_loss'):
                    ex = model.exit_loss(y, wt, ls, a)
                    if ex is not None:
                        loss = loss + ex
                return loss
            loss = forward_loss()
            scaler.scale(loss).backward()
            if use_sam:
                sam_perturb_and_reforward(model, opt, scaler, a.sam_rho, forward_loss)
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            tot += loss.detach().float()
            step += 1
        if not torch.isfinite(tot):
            raise FloatingPointError(f'Non-finite loss in {task}/{tag} epoch {ep}')
        ev = ema.m if ema is not None else model
        pv = predict(ev, feed, va, device, ctx.amp, a.eval_batch_size)
        vf, vacc, vnll = macro_f1(yv, pv), float((pv.argmax(1) == yv).mean()), nll(yv, pv)
        hist.append({'Epoch': ep, 'Train_loss': float(tot) / steps, 'Val_MacroF1': vf, 'Val_Accuracy': vacc,
                     'Val_NLL': vnll})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            log(f'[{task}] {name:16s} s{seed} ep{ep:03d}/{epochs} loss={float(tot) / steps:.4f} val-F1={vf:.4f} '
                f'val-acc={vacc:.4f} ({time.perf_counter() - t_ep:.1f}s/ep)')
        key = (round(vf, 6), -vnll)
        if best_key is None or key > best_key:
            best_key, best_ep, stale = key, ep, 0
            best = {k: v.detach().cpu().clone() for k, v in ev.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                log(f'[{task}] {name} s{seed}: early stop at epoch {ep} (best epoch {best_ep}, val-F1 {best_key[0]:.4f})')
                break
    ev = ema.m if ema is not None else model
    ev.load_state_dict(best)
    extra, cal = {}, None
    if axis and getattr(ev, 'h1', None) is not None:
        cal = calibrate_exits(ev, feed, va, yv, device, ctx.amp, a.eval_batch_size)
        ev.combine, ev.exit_tau = cal['combine'], None
        extra = {'combine': cal['combine'], 'exit_tau': cal['tau']}
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix('.tmp')
    torch.save({'model': best, 'task': task, 'name': name, 'seed': seed, 'cfg': model_cfg(a), 'meta': meta,
                'best_epoch': best_ep, 'extra': extra,
                'scaler': None if img else {'med': med.tolist(), 'scale': scale.tolist()}}, tmp)
    os.replace(tmp, ckpt)
    pv = predict(ev, feed, va, device, ctx.amp, a.eval_batch_size)
    pt, depth, ecounts = predict(ev, feed, te, device, ctx.amp, a.eval_batch_size, record=True)
    yt = data.label[te]
    metrics, cm = score(yt, pt)
    diag = {'bn_fixed': int(getattr(model, 'bn_fixed', 0))}
    vf_bn = bn_health(ev, feed, va, device, ctx.amp, a.eval_batch_size, yv)
    if vf_bn is not None:
        diag['val_f1_eval'] = macro_f1(yv, pv)
        diag['val_f1_bn_batchstats'] = vf_bn
    core = getattr(ev, 'core', None)
    if depth is not None:
        diag['depth_map_per_class'] = [depth[yt == c].mean(0).round(4).tolist() if (yt == c).any() else None
                                       for c in range(NC)]
        if img:
            diag['grid'] = list(map(int, ev.grid))
        if core is not None and core.routed:
            diag.update(routing_overlap(depth, yt, len(core.keep)))
    if ecounts is not None:
        diag['expert_util'] = (ecounts / max(1.0, ecounts.sum())).round(4).tolist()
    if core is not None and core.routed:
        core.force_all = True
        try:
            diag['route_all_dF1'] = macro_f1(yt, predict(ev, feed, te, device, ctx.amp, a.eval_batch_size)) - \
                metrics['f1']
        finally:
            core.force_all = False
    if getattr(ev, 'sym', None) is not None:
        diag['sym_gamma_abs'] = float(ev.sym.gamma.detach().abs().mean())
    if axis:
        p1t, p2t, att = predict_exits(ev, feed, te, device, ctx.amp, a.eval_batch_size)
        if att is not None:
            diag['attn_map_per_class'] = [att[yt == c].mean(0).round(5).tolist() if (yt == c).any() else None
                                          for c in range(NC)]
            diag['sym_beta'] = ev.h2.beta.detach().cpu().tolist()
        if cal is not None:
            use = p1t.max(1) >= cal['tau']
            pol = np.where(use[:, None], p1t, pt)
            mp, _ = score(yt, pol)
            ev.exit_tau = 0.0
            fl1 = count_flops(ev, (feed.batch(torch.as_tensor(te[:1], device=device))[0].float().cpu().contiguous(),))
            ev.exit_tau = None
            diag['exit'] = dict(cal, test_exit_frac=float(use.mean()), test_acc_exit=mp['acc'], test_f1_exit=mp['f1'],
                                exit1_acc=float((p1t.argmax(1) == yt).mean()), exit1_f1=macro_f1(yt, p1t),
                                final_only_acc=float((p2t.argmax(1) == yt).mean()), final_only_f1=macro_f1(yt, p2t),
                                flops_exit1=fl1)
        if not a.no_tta:
            ptt = predict_tta(ev, feed, te, device, ctx.amp, a.eval_batch_size)
            mt, _ = score(yt, ptt)
            diag['tta'] = {k: mt[k] for k in ['acc', 'f1', 'auroc'] + [f'F1|{short_cls(c)}' for c in CLASSES]}
    ext = None
    if img and T['ext'] is not None:
        T['ext_feed'].cl = feed.cl
        pe = predict(ev, T['ext_feed'], np.arange(len(T['ext'])), device, ctx.amp, a.eval_batch_size)
        em, ecm = score(T['ext'].label, pe)
        ext = {'fp': T['ext_fp'], 'metrics': em, 'confusion': ecm.tolist(), 'pred': pe.argmax(1).tolist()}
    example = (feed.batch(torch.as_tensor(te[:1], device=device))[0].float().cpu(),) if img else \
        tuple(t.float().cpu() for t in feed.batch(torch.as_tensor(te[:1], device=device)))
    if img:
        example = (example[0].contiguous(),)
    flops = count_flops(ev, example)
    if 'exit' in diag:
        fr = diag['exit']['test_exit_frac']
        diag['exit']['flops_full'] = flops
        diag['exit']['flops_expected_with_exit'] = fr * diag['exit']['flops_exit1'] + (1 - fr) * flops
    res = {'fingerprint': job_fingerprint(a, task, name, seed, data, parts), 'Task': task, 'Model': name, 'Seed': seed,
           'Kind': 'torch', 'Best_epoch': best_ep, 'Epochs_run': len(hist), 'Val_MacroF1': best_key[0],
           'Minutes': (time.perf_counter() - t0) / 60, 'Device': ctx.device_name, 'AMP': ctx.amp,
           'Params_total': param_count(ev), 'Params_active': active_params(ev),
           'FLOPs': flops, 'N_train': len(tr), 'N_val': len(va), 'N_test': len(te),
           'Train_class_counts': counts.tolist(), 'Class_weights': list(map(float, w)),
           'metrics': metrics, 'confusion': cm.tolist(), 'diag': diag, 'ext': ext, 'history': hist,
           'test_pred': pt.argmax(1).tolist(), 'test_prob': np.round(pt, 5).tolist(), 'checkpoint': str(ckpt)}
    jpath.parent.mkdir(parents=True, exist_ok=True)
    write_json(jpath, res)
    log(f'TEST [{task}] {name} s{seed}: acc={metrics["acc"]:.4f} F1={metrics["f1"]:.4f} AUROC={metrics["auroc"]:.4f} '
        f'| per-class F1 ' + ' '.join(f'{short_cls(c)}={metrics["F1|" + short_cls(c)]:.3f}' for c in CLASSES)
        + f' | best ep {best_ep} | {res["Minutes"]:.1f} min')
    if 'exit' in diag:
        e = diag['exit']
        log(f'      early exit (tau {e["tau"]:.3f}, combine={e["combine"]}): {100 * e["test_exit_frac"]:.1f}% of test slices '
            f'exit at stride 16; acc {e["test_acc_exit"]:.4f} F1 {e["test_f1_exit"]:.4f}')
    if 'tta' in diag:
        log(f'      TTA (secondary): acc {diag["tta"]["acc"]:.4f} F1 {diag["tta"]["f1"]:.4f}')
    del model, ema, opt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res


def train_sklearn(ctx, task, name, seed):
    """Classical tabular baselines; hyper-parameters chosen on the validation split (macro-F1), test used once."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    a, out = ctx.a, ctx.out
    T = ctx.task(task)
    data, parts = T['data'], T['splits'][seed]
    tr, va, te = parts['train'], parts['val'], parts['test']
    tag, jpath, ckpt = job_paths(out, task, name, seed)
    seed_all(seed)
    t0 = time.perf_counter()
    counts, w = class_weights(data.label[tr], a)
    cw = {c: float(w[c]) for c in range(NC)}
    med, scale = robust_scaler(data.X, tr)
    z, mask = tab_arrays(data.X, med, scale)
    ytr, yv, yt = data.label[tr], data.label[va], data.label[te]
    if name == 'LogReg':
        Xall = np.concatenate([z, mask], 1)
        grid = [{'C': c} for c in (0.01, 0.1, 1.0, 10.0)]

        def fit(g):
            m = LogisticRegression(C=g['C'], max_iter=5000, class_weight=cw)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return m.fit(Xall[tr], ytr)

        def size(m): return int(m.coef_.size + m.intercept_.size)
    elif name == 'HistGBM':
        Xall = data.X
        grid = [{'lr': lr, 'leaves': lv} for lr in (0.05, 0.1) for lv in (15, 31)]

        def fit(g):
            m = HistGradientBoostingClassifier(learning_rate=g['lr'], max_leaf_nodes=g['leaves'], max_iter=300,
                                               l2_regularization=1.0, class_weight=cw, early_stopping=False,
                                               random_state=seed)
            return m.fit(Xall[tr], ytr)

        def size(m): return int(sum(len(p.nodes) for it in m._predictors for p in it))
    else:   # XGBoost
        import xgboost as xgb
        Xall = data.X
        grid = [{'depth': d} for d in (3, 5)]
        dev = 'cuda' if ctx.device.type == 'cuda' else 'cpu'

        def fit(g):
            kw = dict(n_estimators=800, learning_rate=0.05, max_depth=g['depth'], subsample=0.8, colsample_bytree=0.6,
                      tree_method='hist', random_state=seed, objective='multi:softprob', eval_metric='mlogloss',
                      early_stopping_rounds=50)
            try:
                m = xgb.XGBClassifier(device=dev, **kw)
                m.fit(Xall[tr], ytr, sample_weight=w[ytr], eval_set=[(Xall[va], yv)], verbose=False)
            except (TypeError, ValueError, xgb.core.XGBoostError):
                m = xgb.XGBClassifier(**kw)
                m.fit(Xall[tr], ytr, sample_weight=w[ytr], eval_set=[(Xall[va], yv)], verbose=False)
            return m

        def size(m):
            return int(m.get_booster().trees_to_dataframe().shape[0])
    best = None
    for g in grid:
        m = fit(g)
        pv = m.predict_proba(Xall[va])
        key = (round(macro_f1(yv, pv), 6), -nll(yv, pv))
        if best is None or key > best[0]:
            best = (key, g, m)
    key, g, m = best
    pt = m.predict_proba(Xall[te])
    metrics, cm = score(yt, pt)
    blob = pickle.dumps({'model': m, 'med': med, 'scale': scale, 'name': name})
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.with_suffix('.pkl').write_bytes(blob)
    x1 = Xall[te[:1]]
    for _ in range(3):
        m.predict_proba(x1)
    tl = []
    for _ in range(30):
        t1 = time.perf_counter()
        m.predict_proba(x1)
        tl.append((time.perf_counter() - t1) * 1000)
    tl.sort()
    res = {'fingerprint': job_fingerprint(a, task, name, seed, data, parts), 'Task': task, 'Model': name, 'Seed': seed,
           'Kind': 'sklearn', 'Best_epoch': None, 'Epochs_run': None, 'Val_MacroF1': key[0], 'Chosen': g,
           'Minutes': (time.perf_counter() - t0) / 60, 'Device': cpu_name(), 'Params_total': size(m),
           'Params_active': size(m), 'FLOPs': float('nan'), 'N_train': len(tr), 'N_val': len(va), 'N_test': len(te),
           'Train_class_counts': counts.tolist(), 'Class_weights': list(map(float, w)), 'metrics': metrics,
           'confusion': cm.tolist(), 'diag': {}, 'ext': None, 'history': [],
           'Size_MiB': len(blob) / 2 ** 20, 'CPU_ms_inproc': tl[len(tl) // 2],
           'test_pred': pt.argmax(1).tolist(), 'test_prob': np.round(pt, 5).tolist(),
           'checkpoint': str(ckpt.with_suffix('.pkl'))}
    jpath.parent.mkdir(parents=True, exist_ok=True)
    write_json(jpath, res)
    log(f'TEST [{task}] {name} s{seed}: acc={metrics["acc"]:.4f} F1={metrics["f1"]:.4f} AUROC={metrics["auroc"]:.4f} '
        f'(chosen {g}) | {res["Minutes"]:.1f} min')
    return res


def run_job(ctx, task, name, seed):
    T = ctx.task(task)
    prev = load_finished(ctx.a, ctx.out, task, name, seed, T['data'], T['splits'], T['ext_fp'])
    if prev is not None:
        log(f'RESUME: reusing finished run {task}/{name}_seed{seed}')
        return prev
    if name in SKLEARN_MODELS:
        return train_sklearn(ctx, task, name, seed)
    return train_torch(ctx, task, name, seed)


# ============================================================================= workers / scheduling
def cuda_smoke_test():
    try:
        m = nn.Conv2d(3, 8, 3).cuda()
        with torch.autocast('cuda'):
            m(torch.randn(2, 3, 16, 16, device='cuda')).float().mean().backward()
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        cap = torch.cuda.get_device_capability(0)
        raise RuntimeError(f'CUDA kernel test failed on {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}): {e}. '
                           'On a P100 install an older CUDA build of torch or choose "GPU T4 x2".') from e


def claim(claim_dir, tag):
    try:
        os.close(os.open(os.path.join(claim_dir, tag + '.claim'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def enc_jobs(jobs): return ','.join(f'{t}|{m}|{s}' for t, m, s in jobs)


def dec_jobs(s):
    out = []
    for item in s.split(','):
        if item.strip():
            t, m, sd = item.split('|')
            out.append((t, m, int(sd)))
    return out


def worker_loop(ctx, jobs, claim_dir=None):
    for task, name, seed in jobs:
        if claim_dir and not claim(claim_dir, f'{task}__{name}__{seed}'):
            continue
        run_job(ctx, task, name, seed)


def worker_main(a, out):
    (out / 'logs').mkdir(exist_ok=True)
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', 'cpu')
    _LOG['prefix'] = f'[w{a.worker_id}|gpu{gpu}] '
    _LOG['fh'] = open(out / 'logs' / f'worker{a.worker_id}.log', 'a')
    try:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // max(1, a.parallel)))
        if device.type == 'cuda':
            cuda_smoke_test()
        ctx = Ctx(a, out, device)
        log(f'worker ready on {ctx.device_name} (amp={ctx.amp})')
        worker_loop(ctx, dec_jobs(a.jobs), a.claim_dir)
    except BaseException:  # noqa: BLE001
        log('WORKER FAILED:\n' + traceback.format_exc())
        sys.exit(1)


def n_workers_auto(a):
    if a.parallel > 0:
        return a.parallel
    return max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1


def _has_marker(path):
    try:
        with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
            return SCRIPT_MARKER in fh.read()
    except OSError:
        return False


def script_path(out):
    """A real .py file holding THIS script (for worker / edge subprocesses); recovers pasted notebook code."""
    for c in (globals().get('__file__'), sys.argv[0] if sys.argv else None):
        if c and str(c).endswith('.py') and os.path.isfile(c) and _has_marker(c):
            return os.path.abspath(c)
    try:
        from IPython import get_ipython
        ip = get_ipython()
        src = ip.user_ns['_ih'][-1] if ip is not None else ''
    except Exception:  # noqa: BLE001
        src = ''
    if SCRIPT_MARKER in src:
        path = out / '_sort_script_for_workers.py'
        path.write_text('\n'.join(ln for ln in src.splitlines() if not ln.lstrip().startswith(('!', '%'))) + '\n')
        return str(path)
    return None


def _pump(stream, fh):
    for line in iter(stream.readline, ''):
        print(line, end='', flush=True)
        if fh is not None:
            fh.write(line)
            fh.flush()


class MainState:
    """Main-process view of every task (for resume checks) + an optional in-process training context."""

    def __init__(self, a, out):
        self.a, self.out, self.tasks, self.ctx = a, out, {}, None

    def view(self, task):
        if task not in self.tasks:
            data, splits, ext = load_task(self.out, task, self.a)
            self.tasks[task] = (data, splits, digest(ext) if ext is not None else None)
        configure_task(task, self.a.merge_moderate)
        return self.tasks[task]

    def done(self, job):
        task, name, seed = job
        data, splits, efp = self.view(task)
        return load_finished(self.a, self.out, task, name, seed, data, splits, efp)


def run_jobs(state, jobs, phase):
    a, out = state.a, state.out
    todo = [j for j in jobs if state.done(j) is None]
    if not todo:
        log(f'{phase}: all {len(jobs)} runs already finished (resume)')
        return
    n = min(n_workers_auto(a), len(todo))
    script = script_path(out) if n > 1 else None
    if n <= 1 or script is None:
        if n > 1:
            log('WARNING: this script is not available as a .py file -> running sequentially on one GPU. Save it as '
                'alzheimer_sort_kaggle.py and run `!python alzheimer_sort_kaggle.py ...` to use both GPUs.')
        if state.ctx is None:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            if device.type == 'cuda':
                cuda_smoke_test()
            state.ctx = Ctx(a, out, device)
            log(f'device: {state.ctx.device_name} (amp={state.ctx.amp})')
        worker_loop(state.ctx, todo)
    else:
        cdir = out / 'claims' / f'{phase}_{int(time.time())}'
        cdir.mkdir(parents=True, exist_ok=True)
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        log(f'{phase}: {len(todo)} runs on {n} parallel workers ({n_gpu} GPU(s))')
        procs = []
        try:
            for k in range(n):
                env = dict(os.environ, PYTHONUNBUFFERED='1')
                if n_gpu:
                    env['CUDA_VISIBLE_DEVICES'] = str(k % n_gpu)
                cmd = [sys.executable, '-u', script, *a.argv, '--worker', '--worker-id', str(k), '--claim-dir',
                       str(cdir), '--jobs', enc_jobs(todo), '--parallel', str(n)]
                procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, bufsize=1))
            pumps = [threading.Thread(target=_pump, args=(p.stdout, _LOG['fh']), daemon=True) for p in procs]
            for t in pumps:
                t.start()
            codes = [p.wait() for p in procs]
            for t in pumps:
                t.join(timeout=10)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
        if any(codes):
            log(f'WARNING: worker exit codes {codes}; see {out / "logs"}')
    missing = [f'{t}/{m}_seed{s}' for t, m, s in jobs if state.done((t, m, s)) is None]
    if missing:
        raise RuntimeError(f'{phase}: runs did not finish: {missing[:10]}{" ..." if len(missing) > 10 else ""}. '
                           f'See {out / "logs"}')


# ============================================================================= edge benchmark (fresh CPU process)
EDGE_WORKER = r'''
import sys, json, time, gc, resource, importlib.util
script, ckpt, threads, runs, warm, inp, mode = sys.argv[1:8]
import torch
torch.set_num_threads(int(threads))
def rss(key):
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float('nan')
spec = importlib.util.spec_from_file_location('sortmod', script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
state = torch.load(ckpt, map_location='cpu', weights_only=False)
ex = tuple(torch.load(inp, weights_only=False))
gc.collect()
base = rss('VmRSS:')
m = mod.build_model(state['task'], state['name'], state['cfg'], state['meta'], pretrained=False)
m.load_state_dict(state['model'])
m.eval()
for k, v in (state.get('extra') or {}).items():
    setattr(m, k, v)
if hasattr(m, 'exit_tau') and mode != 'exit':
    m.exit_tau = None
n_ex = ex[0].shape[0]
exits = 0
with torch.inference_mode():
    for i in range(int(warm)):
        m(*(t[i % n_ex:i % n_ex + 1] for t in ex))
    ts = []
    for r in range(max(int(runs), n_ex)):
        i = r % n_ex
        xi = tuple(t[i:i + 1] for t in ex)
        t0 = time.perf_counter(); m(*xi); ts.append((time.perf_counter() - t0) * 1000.0)
        exits += int(bool(getattr(m, 'exited', False)))
peak = rss('VmHWM:')
if peak != peak:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
mean_ms = sum(ts) / len(ts)
ts.sort()
print(json.dumps({'median_ms': ts[len(ts) // 2], 'mean_ms': mean_ms, 'p90_ms': ts[int(0.9 * (len(ts) - 1))],
                  'model_ram_mb': peak - base, 'exit_frac': exits / len(ts)}))
'''


def file_mib(obj):
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as fh:
        path = fh.name
    try:
        torch.save(obj, path)
        return os.path.getsize(path) / 2 ** 20
    finally:
        os.remove(path)


def edge_example(task, data, state, idx, n=1):
    if task == 'mri':
        sel = np.atleast_1d(idx)[:n] if n > 1 else [int(np.atleast_1d(idx)[0])]
        x = torch.from_numpy(data.img[sel]).float().div(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
        return (x.contiguous(),)
    sc = state['scaler']
    i0 = int(np.atleast_1d(idx)[0])
    z, m = tab_arrays(data.X[i0:i0 + 1], np.asarray(sc['med'], np.float32), np.asarray(sc['scale'], np.float32))
    return torch.from_numpy(z), torch.from_numpy(m)


def run_edge_worker(script, ckpt, t, runs, inp, mode):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t))
    try:
        proc = subprocess.run([sys.executable, '-c', EDGE_WORKER, script, str(ckpt), str(t), str(runs), '10', str(inp),
                               mode], env=env, capture_output=True, text=True, timeout=1800)
        if proc.returncode == 0:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        log(f'  edge worker failed: {proc.stderr[-400:]}')
    except (subprocess.SubprocessError, json.JSONDecodeError, IndexError) as e:
        log(f'  edge worker error: {e}')
    return None


def edge_benchmark(a, out, task, name, data, test_idx, ckpt=None):
    """CPU latency (batch 1; 1 thread and all threads), model RAM and file size of the first seed's checkpoint,
    timed in a FRESH process that rebuilds the model from this script. AXIS models with an early exit are also timed
    with the exit active, image by image over 64 real test slices (mean latency + measured exit fraction)."""
    ckpt = ckpt or job_paths(out, task, name, a.seed_list[0])[2]
    res = {'Model': name}
    if name in SKLEARN_MODELS:
        r = json.loads(job_paths(out, task, name, a.seed_list[0])[1].read_text())
        res.update(Size_MiB=r['Size_MiB'], CPU_1thr_ms=r['CPU_ms_inproc'], CPU_allthr_ms=r['CPU_ms_inproc'],
                   Model_RAM_MB=float('nan'), note='scikit-learn/xgboost predict_proba, in-process')
        return res
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = state['model']
    res['Size_MiB'] = file_mib(sd)
    res['Size_fp16_MiB'] = file_mib({k: v.half() if v.is_floating_point() else v for k, v in sd.items()})
    ex = edge_example(task, data, state, int(test_idx[0]))
    edir = out / task / 'edge'
    edir.mkdir(exist_ok=True)
    inp = edir / f'{name}_input.pt'
    torch.save(list(ex), inp)
    script = script_path(out)
    threads = sorted({1, max(1, os.cpu_count() or 1)})
    for t in threads:
        key = 'CPU_1thr_ms' if t == 1 else 'CPU_allthr_ms'
        r = None
        if script:
            r = run_edge_worker(script, ckpt, t, a.edge_runs, inp, 'full')
        if r is None:
            m = build_model(task, name, state['cfg'], state['meta'], pretrained=False)
            m.load_state_dict(sd)
            m.eval()
            for k, v in (state.get('extra') or {}).items():
                setattr(m, k, v)
            if hasattr(m, 'exit_tau'):
                m.exit_tau = None
            old = torch.get_num_threads()
            torch.set_num_threads(t)
            with torch.inference_mode():
                for _ in range(5):
                    m(*ex)
                tl = []
                for _ in range(a.edge_runs):
                    t0 = time.perf_counter()
                    m(*ex)
                    tl.append((time.perf_counter() - t0) * 1000)
            torch.set_num_threads(old)
            tl.sort()
            r = {'median_ms': tl[len(tl) // 2], 'model_ram_mb': float('nan')}
            res['note'] = 'in-process timing (fresh-process benchmark unavailable)'
        res[key] = r['median_ms']
        if t == 1:
            res['Model_RAM_MB'] = r['model_ram_mb']
    if len(threads) == 1:
        res['CPU_allthr_ms'] = res['CPU_1thr_ms']
    res['CPU_threads_all'] = threads[-1]
    tau = (state.get('extra') or {}).get('exit_tau')
    if script and task == 'mri' and tau is not None and tau <= 1.0:
        inp2 = edir / f'{name}_input64.pt'
        torch.save(list(edge_example(task, data, state, np.asarray(test_idx), n=64)), inp2)
        rf = run_edge_worker(script, ckpt, 1, 64, inp2, 'full')
        rx = run_edge_worker(script, ckpt, 1, 64, inp2, 'exit')
        if rf and rx:
            res.update(CPU_1thr_full_mean_ms=rf['mean_ms'], CPU_1thr_exit_mean_ms=rx['mean_ms'],
                       Edge_exit_frac=rx['exit_frac'], Exit_tau=tau)
            log(f'EDGE [{task}] {name}: early exit (tau {tau}) mean {rx["mean_ms"]:.2f} ms vs full depth '
                f'{rf["mean_ms"]:.2f} ms over 64 test slices ({100 * rx["exit_frac"]:.0f}% exited)')
    log(f'EDGE [{task}] {name}: 1-thread {res["CPU_1thr_ms"]:.2f} ms | {threads[-1]}-thread '
        f'{res["CPU_allthr_ms"]:.2f} ms | {res["Size_MiB"]:.2f} MiB')
    return res


# ============================================================================= analysis helpers
def f(x, spec='.4f'):
    try:
        if x is None or not np.isfinite(x):
            return 'n/a'
    except TypeError:
        return str(x)
    return format(x, spec)


def pct(x, d=2): return f(100 * x, f'.{d}f') if x is not None and np.isfinite(x) else 'n/a'


def pm(m, s, spec='.4f'): return f'{f(m, spec)} ± {f(s, spec)}' if s is not None and np.isfinite(s) else f(m, spec)


def pmp(m, s): return f'{pct(m)} ± {pct(s)}' if s is not None and np.isfinite(s) else pct(m)


def cip(m, lo, hi): return f'{pct(m)} [{pct(lo)}, {pct(hi)}]'


def pp(x): return f'{100 * x:+.2f}' if x is not None and np.isfinite(x) else 'n/a'


def pp_ci(m, lo, hi): return f'{pp(m)} [{pp(lo)}, {pp(hi)}]'


def pfmt(p):
    if p is None or not np.isfinite(p):
        return 'n/a'
    return '<0.0001' if p < 1e-4 else f'{p:.4f}'


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for row in df.itertuples(index=False):
        lines.append('| ' + ' | '.join(str(v) for v in row) + ' |')
    return '\n'.join(lines)


def set_style():
    plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
                         'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                         'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                         'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})


_PROP = {'name': 'SORT'}


def role_of(task, m):
    P = _PROP['name']
    if m == P:
        return 'proposed'
    if P == 'AXIS':
        if is_axis(m):
            return 'ablation'
        return 'previous' if is_sort(m) else 'baseline'
    if is_sort(m):
        return 'ablation'
    return 'other' if is_axis(m) else 'baseline'


def model_colors(models):
    return {m: ('#d1342f' if m == _PROP['name'] else PALETTE[i % len(PALETTE)]) for i, m in enumerate(models)}


# ============================================================================= per-task analysis
def analyse_task(a, out, task, models, data, splits, info, edge):
    configure_task(task, a.merge_moderate)
    seeds = a.seed_list
    te = splits[seeds[0]]['test']
    y, groups = data.label[te], data.group[te]
    R = {m: [json.loads(job_paths(out, task, m, s)[1].read_text()) for s in seeds] for m in models}
    preds = {m: np.array([r['test_pred'] for r in R[m]], dtype=np.int64) for m in models}
    probs = {m: np.array([r['test_prob'] for r in R[m]], dtype=np.float64) for m in models}
    st = Stats(y, groups, preds, a.bootstrap, a.split_seed)
    P = proposed_of(models)
    _PROP['name'] = P or 'SORT'
    base = [m for m in models if role_of(task, m) == 'baseline']
    abl = [m for m in models if role_of(task, m) == 'ablation']
    prev = [m for m in models if role_of(task, m) == 'previous']
    has_sort = P is not None
    val = {m: float(np.mean([r['Val_MacroF1'] for r in R[m]])) for m in models}
    best_base = max(base, key=lambda m: val[m]) if base else None
    E = {e['Model']: e for e in (edge or [])}
    fig_dir = out / task / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    def runs_mean(m, key):
        v = [r['metrics'].get(key, float('nan')) for r in R[m]]
        return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else float('nan'))

    # ---- overall table
    rows, overall = [], {}
    for m in models:
        acc, f1v = st.ci(m, 'acc'), st.ci(m, 'f1')
        r0 = R[m][0]
        e = E.get(m, {})
        rec = {'Model': m, 'Role': role_of(task, m), 'Val_F1': val[m], 'Acc': acc, 'F1': f1v,
               'BAcc': st.ci(m, 'bacc'), 'MCC': st.ci(m, 'mcc'), 'Kappa': st.ci(m, 'kappa'), 'QWK': st.ci(m, 'qwk'),
               'AUROC': runs_mean(m, 'auroc'), 'ECE': runs_mean(m, 'ece'), 'Brier': runs_mean(m, 'brier'),
               'Screen_AUROC': runs_mean(m, 'screen_auroc'), 'Screen_Sens': st.ci(m, 'sens'),
               'Screen_Spec': st.ci(m, 'spec'), 'Gross': runs_mean(m, 'gross'),
               'Params': r0['Params_total'], 'Active': r0['Params_active'], 'FLOPs': r0['FLOPs'],
               'Size_MiB': e.get('Size_MiB', r0.get('Size_MiB', float('nan'))),
               'CPU_1thr_ms': e.get('CPU_1thr_ms', float('nan')), 'CPU_allthr_ms': e.get('CPU_allthr_ms', float('nan')),
               'RAM_MB': e.get('Model_RAM_MB', float('nan')),
               'Minutes': float(np.mean([r['Minutes'] for r in R[m]])),
               'Best_epoch': [r['Best_epoch'] for r in R[m]]}
        overall[m] = rec
        rows.append({'Model': (f'**{P} (proposed)**' if m == P else m), 'Val F1 %': pmp(val[m], float(np.std(
            [r['Val_MacroF1'] for r in R[m]], ddof=1)) if len(seeds) > 1 else float('nan')),
            'Accuracy % [95% CI]': cip(acc[0], acc[1], acc[2]), 'Macro-F1 % [95% CI]': cip(f1v[0], f1v[1], f1v[2]),
            'Acc sd': pct(acc[3]), 'Bal. acc %': pct(rec['BAcc'][0]), 'MCC': f(rec['MCC'][0]),
            'Kappa': f(rec['Kappa'][0]), 'QWK': f(rec['QWK'][0]), 'AUROC': pm(*rec['AUROC']),
            'ECE': f(rec['ECE'][0]), 'Brier': f(rec['Brier'][0])})
    t_overall = pd.DataFrame(rows)
    eff_rows = []
    for m in models:
        o = overall[m]
        sk = m in SKLEARN_MODELS
        eff_rows.append({'Model': m, 'Params (M)': ('n/a (trees)' if sk and m != 'LogReg' else f(o['Params'] / 1e6, '.3f')),
                         'Active params (M)': '' if sk else f(o['Active'] / 1e6, '.3f'),
                         'GFLOPs': f(o['FLOPs'] / 1e9, '.3f') if np.isfinite(o['FLOPs']) else 'n/a',
                         'Size MiB': f(o['Size_MiB'], '.2f'), 'CPU 1-thr ms': f(o['CPU_1thr_ms'], '.2f'),
                         'CPU all-thr ms': f(o['CPU_allthr_ms'], '.2f'), 'RAM MB': f(o['RAM_MB'], '.0f'),
                         'Train min/run': f(o['Minutes'], '.1f')})
    t_eff = pd.DataFrame(eff_rows)

    # ---- per-class
    long_rows = []
    order = [int(i) for i in np.argsort(ORD_RANK)]          # tables and figures in severity order
    cls = [short_cls(CLASSES[i]) for i in order]
    for m in models:
        for c, cname in zip(cls, [CLASSES[i] for i in order]):
            row = {'Model': m, 'Class': cname, 'Support': int((y == CLASSES.index(cname)).sum())}
            for key, lab in (('P', 'Precision'), ('R', 'Recall'), ('S', 'Specificity'), ('F1', 'F1'),
                             ('OA', 'OvR_Accuracy')):
                mu, lo, hi, sd = st.ci(m, f'{key}|{c}')
                row.update({lab: mu, f'{lab}_sd': sd, f'{lab}_lo': lo, f'{lab}_hi': hi})
            row['AUROC'], row['AUROC_sd'] = runs_mean(m, f'AUC|{c}')
            long_rows.append(row)
    per_class = pd.DataFrame(long_rows)
    per_class.to_csv(out / task / 'per_class_metrics.csv', index=False)

    def pc_table(lab):
        rows = []
        for m in models:
            d = per_class[per_class.Model == m]
            rows.append({'Model': m, **{c: pmp(v, s) for c, v, s in zip(cls, d[lab], d[f'{lab}_sd'])}})
        return pd.DataFrame(rows)
    t_pc = {lab: pc_table(lab) for lab in ('F1', 'Recall', 'Precision', 'Specificity', 'OvR_Accuracy')}
    rows = []
    for m in models:
        d = per_class[per_class.Model == m]
        rows.append({'Model': m, **{c: pm(v, s) for c, v, s in zip(cls, d['AUROC'], d['AUROC_sd'])}})
    t_pc['AUROC'] = pd.DataFrame(rows)
    detail = []
    for m in [x for x in (P, best_base) if x]:
        d = per_class[per_class.Model == m]
        for _, r in d.iterrows():
            detail.append({'Model': m, 'Class': r.Class, 'n test': r.Support,
                           'Precision % [CI]': cip(r.Precision, r.Precision_lo, r.Precision_hi),
                           'Recall = class acc. % [CI]': cip(r.Recall, r.Recall_lo, r.Recall_hi),
                           'Specificity % [CI]': cip(r.Specificity, r.Specificity_lo, r.Specificity_hi),
                           'F1 % [CI]': cip(r.F1, r.F1_lo, r.F1_hi),
                           'OvR accuracy % [CI]': cip(r.OvR_Accuracy, r.OvR_Accuracy_lo, r.OvR_Accuracy_hi),
                           'AUROC': pm(r.AUROC, r.AUROC_sd)})
    t_detail = pd.DataFrame(detail)

    # ---- comparisons
    comps = []
    if has_sort:
        for fam, others, metric in ((f'primary: {P} vs baselines (macro-F1)', base, 'f1'),
                                    (f'secondary: {P} vs baselines (accuracy)', base, 'acc'),
                                    (f'ablation: {P} vs its ablations / controls (macro-F1)', abl, 'f1'),
                                    (f'previous: {P} vs the previous design (macro-F1)', prev, 'f1'),
                                    (f'previous-acc: {P} vs the previous design (accuracy)', prev, 'acc')):
            cs = [dict(st.compare(P, b, metric), Family=fam) for b in others]
            for c, ph in zip(cs, holm([c['p_primary'] for c in cs])):
                c['p_holm'] = ph
                c['Effect'] = classify_effect(c)
            comps += cs
    cdf = pd.DataFrame(comps)
    if len(cdf):
        cdf.to_csv(out / task / 'comparisons.csv', index=False)
    t_comp = pd.DataFrame([{'Family': c['Family'].split(':')[0], f'{P} vs': c['B'],
                            'Δ pp [hier. 95% CI]': pp_ci(c['mean_diff'], c['hier_lo'], c['hier_hi']),
                            f'seeds {P}>other': f"{c['seed_wins']}/{c['S']}", "Cohen's dz": f(c['dz'], '.2f'),
                            'p (paired t)': pfmt(c['t_p']), 'p (sign-flip)': pfmt(c['perm_p']),
                            'p (Holm)': pfmt(c['p_holm']), 'Effect': c['Effect']} for c in comps])
    pcc = []
    if has_sort and best_base:
        for c in cls:
            r = st.compare(P, best_base, f'F1|{c}')
            pcc.append({'Class': c, 'ΔF1 pp [hier. 95% CI]': pp_ci(r['mean_diff'], r['hier_lo'], r['hier_hi']),
                        f'seeds {P}>base': f"{r['seed_wins']}/{r['S']}",
                        'CI excludes 0': 'yes' if (r['hier_lo'] > 0 or r['hier_hi'] < 0) else 'no'})
            r2 = st.compare(P, best_base, f'R|{c}')
            pcc[-1]['ΔRecall pp [CI]'] = pp_ci(r2['mean_diff'], r2['hier_lo'], r2['hier_hi'])
    t_pcc = pd.DataFrame(pcc)

    # ---- Friedman / Nemenyi
    fr = {k: friedman({m: st.obs[k][st.k[m]] for m in models}) for k in ('f1', 'acc')} if len(models) >= 3 else {}

    # ---- seed-ensembles + McNemar
    ens = {}
    for m in models:
        pe = probs[m].mean(0)
        sm, _ = score(y, pe)
        ens[m] = {'pred': pe.argmax(1), 'acc': sm['acc'], 'f1': sm['f1'], 'prob': pe}
    mc = []
    if has_sort:
        for b in base + abl + prev:
            bb, cc, p = mcnemar(ens[P]['pred'] == y, ens[b]['pred'] == y)
            mc.append({f'{P} vs': b, f'only {P} correct': bb, 'only other correct': cc, 'p (exact McNemar)': p})
        for r, ph in zip(mc, holm([r['p (exact McNemar)'] for r in mc])):
            r['p (Holm)'] = ph
    t_mc = pd.DataFrame([{**r, 'p (exact McNemar)': pfmt(r['p (exact McNemar)']), 'p (Holm)': pfmt(r['p (Holm)'])}
                         for r in mc])
    t_ens = pd.DataFrame([{'Model': m, 'Ensemble acc %': pct(ens[m]['acc']), 'Ensemble macro-F1 %': pct(ens[m]['f1'])}
                          for m in models])

    # ---- diagnostics
    diag = {}
    for m in models:
        ds = [r['diag'] for r in R[m]]
        d = {}
        if any('val_f1_bn_batchstats' in x for x in ds):
            d['bn_gap'] = float(np.mean([x['val_f1_bn_batchstats'] - x['val_f1_eval'] for x in ds
                                         if 'val_f1_bn_batchstats' in x]))
        for k in ('route_jaccard', 'route_jaccard_random', 'route_jaccard_within_class', 'route_jaccard_between_class'):
            if any(k in x for x in ds):
                d[k] = float(np.nanmean([x[k] for x in ds if k in x]))
        if any('route_all_dF1' in x for x in ds):
            d['route_all_dF1'] = float(np.mean([x['route_all_dF1'] for x in ds if 'route_all_dF1' in x]))
        if any('expert_util' in x for x in ds):
            d['expert_util'] = np.mean([x['expert_util'] for x in ds if 'expert_util' in x], 0).tolist()
        if any('sym_gamma_abs' in x for x in ds):
            d['sym_gamma'] = float(np.mean([x['sym_gamma_abs'] for x in ds if 'sym_gamma_abs' in x]))
        diag[m] = d
    ext_rows = []
    for m in models:
        ex = [r.get('ext') for r in R[m] if r.get('ext')]
        if ex:
            ea = [x['metrics']['acc'] for x in ex]
            ef = [x['metrics']['f1'] for x in ex]
            ext_rows.append({'Model': m, 'External acc %': pmp(np.mean(ea), np.std(ea, ddof=1) if len(ea) > 1 else np.nan),
                             'External macro-F1 %': pmp(np.mean(ef), np.std(ef, ddof=1) if len(ef) > 1 else np.nan),
                             'Internal macro-F1 %': pct(overall[m]['F1'][0])})
    t_ext = pd.DataFrame(ext_rows)

    # ---- AXIS inference modes
    t_axis = pd.DataFrame()
    if P == 'AXIS':
        ds = [r['diag'] for r in R['AXIS']]
        ex = [d['exit'] for d in ds if 'exit' in d]
        rows = []

        def ms(v):
            v = [x for x in v if x is not None and np.isfinite(x)]
            return pmp(np.mean(v), np.std(v, ddof=1) if len(v) > 1 else float('nan')) if v else 'n/a'
        rows.append({'Inference mode': 'full depth (reported everywhere above)',
                     'Accuracy %': ms([r['metrics']['acc'] for r in R['AXIS']]),
                     'Macro-F1 %': ms([r['metrics']['f1'] for r in R['AXIS']]), 'Exit fraction': '0',
                     'GFLOPs / image': f(np.mean([r['FLOPs'] for r in R['AXIS']]) / 1e9, '.3f')})
        if ex:
            rows.append({'Inference mode': 'final exit only', 'Accuracy %': ms([e['final_only_acc'] for e in ex]),
                         'Macro-F1 %': ms([e['final_only_f1'] for e in ex]), 'Exit fraction': '0',
                         'GFLOPs / image': f(np.mean([e['flops_full'] for e in ex]) / 1e9, '.3f')})
            rows.append({'Inference mode': 'stride-16 exit only', 'Accuracy %': ms([e['exit1_acc'] for e in ex]),
                         'Macro-F1 %': ms([e['exit1_f1'] for e in ex]), 'Exit fraction': '1',
                         'GFLOPs / image': f(np.mean([e['flops_exit1'] for e in ex]) / 1e9, '.3f')})
            rows.append({'Inference mode': 'early exit (tau chosen on validation)',
                         'Accuracy %': ms([e['test_acc_exit'] for e in ex]), 'Macro-F1 %': ms([e['test_f1_exit'] for e in ex]),
                         'Exit fraction': f"{np.mean([e['test_exit_frac'] for e in ex]):.2f}",
                         'GFLOPs / image': f(np.mean([e['flops_expected_with_exit'] for e in ex]) / 1e9, '.3f')})
        tt = [d['tta'] for d in ds if 'tta' in d]
        if tt:
            rows.append({'Inference mode': 'TTA, 5 shifts (secondary; baselines had none)',
                         'Accuracy %': ms([t['acc'] for t in tt]), 'Macro-F1 %': ms([t['f1'] for t in tt]),
                         'Exit fraction': '0', 'GFLOPs / image': 'x5'})
        t_axis = pd.DataFrame(rows)
        if ex:
            X_exit_notes = (f"combine rule chosen on validation: {Counter(e['combine'] for e in ex).most_common()}; "
                            f"tau per seed: {[e['tau'] for e in ex]}")
        else:
            X_exit_notes = ''
    else:
        X_exit_notes = ''

    # ---- runs table (CSV)
    pd.DataFrame([{'Task': task, 'Model': r['Model'], 'Seed': r['Seed'], 'Val_F1': r['Val_MacroF1'],
                   'Best_epoch': r['Best_epoch'], **{k: v for k, v in r['metrics'].items()}}
                  for m in models for r in R[m]]).to_csv(out / task / 'all_runs.csv', index=False)

    X = {'task': task, 'models': models, 'seeds': seeds, 'R': R, 'st': st, 'overall': overall, 'base': base, 'abl': abl,
         'P': P, 'prev': prev, 't_axis': t_axis, 'exit_notes': X_exit_notes,
         'best_base': best_base, 'has_sort': has_sort, 't_overall': t_overall, 't_eff': t_eff, 't_pc': t_pc,
         't_detail': t_detail, 'comps': comps, 't_comp': t_comp, 't_pcc': t_pcc, 'friedman': fr, 't_mc': t_mc,
         't_ens': t_ens, 'ens': ens, 'diag': diag, 't_ext': t_ext, 'info': info, 'y': y, 'probs': probs,
         'preds': preds, 'per_class': per_class, 'val': val, 'te': te, 'fig_dir': fig_dir}
    try:
        X['figures'] = make_plots(X, data, a)
    except Exception as e:  # noqa: BLE001 - figures must never kill the report
        log(f'WARNING: plotting failed for {task}: {e}\n{traceback.format_exc()}')
        X['figures'] = []
    return X


# ============================================================================= plots
def make_plots(X, data, a):
    set_style()
    task, models, fig_dir, y = X['task'], X['models'], X['fig_dir'], X['y']
    col = model_colors(models)
    order = [int(i) for i in np.argsort(ORD_RANK)]
    cls = [short_cls(CLASSES[i]) for i in order]           # severity order
    figs = []
    pc = X['per_class']
    # 1 per-class F1 and recall
    for lab in ('F1', 'Recall'):
        show = [m for m in models if role_of(task, m) != 'ablation']
        fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(cls) * len(show) / 2.5), 4.2))
        w = 0.8 / len(show)
        for j, m in enumerate(show):
            d = pc[pc.Model == m]
            ax.bar(np.arange(len(cls)) + (j - (len(show) - 1) / 2) * w, d[lab] * 100, w, yerr=d[f'{lab}_sd'] * 100,
                   color=col[m], label=m, capsize=2, edgecolor='white', linewidth=0.4)
        ax.set_xticks(range(len(cls)), [f'{c}\n(n={int((y == i).sum())})' for i, c in zip(order, cls)])
        lo = max(0, np.nanmin(pc[pc.Model.isin(show)][lab]) * 100 - 10)
        ax.set_ylim(lo, 100.5)
        ax.set_ylabel(f'{"Class accuracy (recall)" if lab == "Recall" else "F1"} %  (mean ± sd over seeds)')
        ax.set_title(f'{TASK_TITLE[task]}: per-class {lab}', fontsize=10)
        ax.legend(fontsize=7, ncol=min(4, len(show)), loc='lower left')
        fig.tight_layout()
        p = fig_dir / f'per_class_{lab.lower()}.png'
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(p)
    # 2 confusion matrices (summed over seeds, row-normalised)
    show = [m for m in (X['P'], X['best_base']) if m]
    fig, axes = plt.subplots(1, len(show), figsize=(5.2 * len(show), 4.6), squeeze=False)
    for ax, m in zip(axes[0], show):
        cm = sum(np.array(r['confusion']) for r in X['R'][m])[np.ix_(order, order)]
        nrm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(nrm, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(NC), cls, rotation=30, ha='right')
        ax.set_yticks(range(NC), cls)
        ax.grid(False)
        for i in range(NC):
            for j in range(NC):
                ax.text(j, i, f'{100 * nrm[i, j]:.1f}%\n({int(cm[i, j])})', ha='center', va='center', fontsize=7,
                        color='white' if nrm[i, j] > 0.5 else INK)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'{m} (predictions of {len(X["seeds"])} seed(s) pooled)', fontsize=9)
    fig.tight_layout()
    p = fig_dir / 'confusion_matrices.png'
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(p)
    # 3 accuracy / latency Pareto
    ov = X['overall']
    pts = [(m, ov[m]['CPU_1thr_ms'], ov[m]['F1'][0], ov[m]['Params']) for m in models
           if np.isfinite(ov[m]['CPU_1thr_ms'])]
    if pts:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        pmax = max(p[3] for p in pts) or 1
        for m, lat, f1v, prm in pts:
            ax.scatter(lat, 100 * f1v, s=40 + 400 * prm / pmax, color=col[m], alpha=0.85, edgecolor='white', zorder=3)
            ax.annotate(m, (lat, 100 * f1v), xytext=(5, 4), textcoords='offset points', fontsize=7)
        ax.set_xscale('log')
        ax.set_xlabel('CPU latency, batch 1, 1 thread (ms, log)')
        ax.set_ylabel('Macro-F1 % (mean over seeds)')
        ax.set_title(f'{TASK_TITLE[task]}: accuracy vs edge cost (marker area ∝ parameters)', fontsize=9)
        fig.tight_layout()
        p = fig_dir / 'pareto_f1_latency.png'
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(p)
    # 4 Friedman mean ranks + Nemenyi CD
    fr = X['friedman'].get('f1')
    if fr:
        rk_order = np.argsort(fr['mean_rank'])
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(models) + 1.4))
        names = [fr['models'][i] for i in rk_order]
        ranks = [fr['mean_rank'][i] for i in rk_order]
        ax.barh(range(len(names)), ranks, color=[col[n] for n in names])
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        if np.isfinite(fr['cd']):
            ax.errorbar(ranks[0], 0, xerr=[[0], [fr['cd']]], color=INK, capsize=4, lw=1.5)
            ax.text(ranks[0] + fr['cd'], 0.35, f' CD = {fr["cd"]:.2f}', fontsize=7, va='center')
        ax.set_xlabel('Mean rank over seeds (1 = best macro-F1)')
        ax.set_title(f'Friedman χ² = {f(fr["chi2"], ".2f")}, p = {pfmt(fr["p"])}', fontsize=9)
        fig.tight_layout()
        p = fig_dir / 'friedman_ranks.png'
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(p)
    # 5 forest plot of SORT comparisons
    comps = [c for c in X['comps'] if c['Metric'] == 'f1']
    if comps:
        fig, ax = plt.subplots(figsize=(7, 0.38 * len(comps) + 1.3))
        for i, c in enumerate(comps):
            clr = '#1baf7a' if c['Effect'] == 'reliable' else '#eda100' if c['Effect'] == 'suggestive' else INK2
            ax.errorbar(100 * c['mean_diff'], i, xerr=[[100 * (c['mean_diff'] - c['hier_lo'])],
                                                        [100 * (c['hier_hi'] - c['mean_diff'])]],
                        fmt='o', color=clr, capsize=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(comps)), [f"{X['P']} − {c['B']}" for c in comps])
        ax.invert_yaxis()
        ax.set_xlabel('Δ macro-F1, pp (hierarchical 95% CI); green = reliable, amber = suggestive')
        fig.tight_layout()
        p = fig_dir / 'forest_sort_comparisons.png'
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(p)
    # 6 reliability diagram (seed-pooled)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for m in show:
        pr = X['probs'][m].reshape(-1, NC)
        yy = np.tile(y, len(X['seeds']))
        conf, ok = pr.max(1), pr.argmax(1) == yy
        edges = np.linspace(0, 1, 11)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (conf > lo) & (conf <= hi)
            if sel.sum() >= 5:
                xs.append(conf[sel].mean())
                ys.append(ok[sel].mean())
        ax.plot(xs, ys, 'o-', color=col[m], label=f'{m} (ECE {f(X["overall"][m]["ECE"][0], ".3f")})')
    ax.plot([0, 1], [0, 1], '--', color=INK2, lw=0.8)
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.legend(fontsize=7)
    ax.set_title('Reliability (all seeds pooled)', fontsize=9)
    fig.tight_layout()
    p = fig_dir / 'reliability.png'
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(p)
    # 7 ROC curves of the SORT seed-ensemble
    if X['P'] in models:
        from sklearn.metrics import roc_curve
        pe = X['ens'][X['P']]['prob']
        fig, ax = plt.subplots(figsize=(5, 4.6))
        for k, c in enumerate(order):
            pos = y == c
            if pos.any() and not pos.all():
                fpr, tpr, _ = roc_curve(pos, pe[:, c])
                ax.plot(fpr, tpr, color=PALETTE[k], label=f'{cls[k]} (AUC {roc_auc_score(pos, pe[:, c]):.3f})')
        ax.plot([0, 1], [0, 1], '--', color=INK2, lw=0.8)
        ax.set_xlabel('False positive rate')
        ax.set_ylabel('True positive rate')
        ax.legend(fontsize=7)
        ax.set_title(f"{X['P']} seed-ensemble: one-vs-rest ROC per class", fontsize=9)
        fig.tight_layout()
        p = fig_dir / 'roc_sort.png'
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(p)
    # 8 routing depth: where does SORT spend computation?
    if X['P'] == 'AXIS':
        ds = [r['diag'] for r in X['R']['AXIS'] if r['diag'].get('attn_map_per_class')]
        if ds and task == 'mri':
            fig, axes = plt.subplots(1, NC, figsize=(3.1 * NC, 3.3))
            for k, (c, ax) in enumerate(zip(order, axes)):
                sel = X['te'][y == c]
                base_img = data.img[sel].mean(0) if len(sel) else np.zeros((a.image_size, a.image_size))
                maps = [np.asarray(d['attn_map_per_class'][c], dtype=float) for d in ds
                        if d['attn_map_per_class'][c] is not None]
                ax.imshow(base_img, cmap='gray')
                if maps:
                    ax.imshow(np.mean(maps, 0), cmap='magma', alpha=0.5,
                              extent=(0, base_img.shape[1], base_img.shape[0], 0))
                ax.set_title(f'{cls[k]} (n={len(sel)})', fontsize=8)
                ax.axis('off')
            fig.suptitle('AXIS final-exit attention (mean over queries, test slices, all seeds)', fontsize=9)
            fig.tight_layout()
            p = fig_dir / 'axis_attention.png'
            fig.savefig(p, dpi=150)
            plt.close(fig)
            figs.append(p)
    if X['P'] == 'SORT' and 'SORT' in models:
        ds = [r['diag'] for r in X['R']['SORT'] if r['diag'].get('depth_map_per_class')]
        if ds:
            maps = [np.nanmean([np.array(d['depth_map_per_class'][c], dtype=float) for d in ds
                                if d['depth_map_per_class'][c] is not None], 0) for c in range(NC)]
            if task == 'mri' and 'grid' in ds[0]:
                gh, gw = ds[0]['grid']
                fig, axes = plt.subplots(1, NC, figsize=(3.1 * NC, 3.3))
                for k, (c, ax) in enumerate(zip(order, axes)):
                    sel = X['te'][y == c]
                    base_img = data.img[sel].mean(0) if len(sel) else np.zeros((a.image_size, a.image_size))
                    ax.imshow(base_img, cmap='gray')
                    dm = np.asarray(maps[c]).reshape(gh, gw)
                    ax.imshow(dm, cmap='magma', alpha=0.55, extent=(0, base_img.shape[1], base_img.shape[0], 0),
                              vmin=1, vmax=len(a.keep))
                    ax.set_title(f'{cls[k]} (n={len(sel)})', fontsize=8)
                    ax.axis('off')
                fig.suptitle(f'SORT: mean recursion depth per location (1 = first pass only, {len(a.keep)} = every '
                             'recursion; class-mean over test inputs)', fontsize=9)
                fig.tight_layout()
            else:
                names = np.asarray(data.names)
                mean_depth = np.nanmean(np.vstack(maps), 0)
                top = np.argsort(-mean_depth)[:20]
                fig, ax = plt.subplots(figsize=(7, 5.5))
                ax.barh(range(len(top)), mean_depth[top], color='#d1342f')
                ax.set_yticks(range(len(top)), [str(names[i])[:40] for i in top], fontsize=7)
                ax.invert_yaxis()
                ax.set_xlabel('Mean recursion depth on test visits')
                ax.set_title('SORT: the 20 variables that receive the most computation', fontsize=9)
                fig.tight_layout()
            p = fig_dir / 'sort_depth.png'
            fig.savefig(p, dpi=150)
            plt.close(fig)
            figs.append(p)
    return figs


# ============================================================================= report
# Per-seed test results of the v4 Kaggle run (official Falah test set, 4 classes, seeds 42-46, val-frac 0.15):
# [accuracy, macro-F1, macro-AUROC, F1 Mild, F1 Moderate, F1 Non, F1 VeryMild]. Used ONLY when the v4 output folder
# (--baseline-results) is not available; then only seed-paired tests are possible.
LOGGED_V4 = {
    'TinyViT_5M': {42: [0.9211, 0.9438, 0.9912, 0.947, 1.0, 0.927, 0.902], 43: [0.9531, 0.9606, 0.9958, 0.937, 1.0, 0.965, 0.941], 44: [0.9336, 0.9499, 0.9924, 0.941, 1.0, 0.945, 0.913], 45: [0.9273, 0.9254, 0.989, 0.922, 0.929, 0.941, 0.911], 46: [0.9516, 0.9611, 0.9966, 0.944, 1.0, 0.96, 0.941]},
    'EfficientNet_B0': {42: [0.9828, 0.9755, 0.9995, 0.968, 0.966, 0.99, 0.978], 43: [0.9805, 0.9746, 0.9986, 0.97, 0.966, 0.987, 0.976], 44: [0.9852, 0.9781, 0.9996, 0.974, 0.966, 0.99, 0.984], 45: [0.9875, 0.9883, 0.9996, 0.976, 1.0, 0.992, 0.985], 46: [0.9812, 0.9671, 0.9996, 0.976, 0.929, 0.987, 0.976]},
    'MobileNetV3_L': {42: [0.968, 0.9461, 0.9975, 0.958, 0.889, 0.979, 0.959], 43: [0.9758, 0.9718, 0.9989, 0.97, 0.966, 0.982, 0.969], 44: [0.9727, 0.9699, 0.9988, 0.97, 0.966, 0.979, 0.965], 45: [0.9703, 0.9757, 0.9979, 0.965, 1.0, 0.978, 0.96], 46: [0.982, 0.9761, 0.9994, 0.973, 0.966, 0.988, 0.977]},
    'SqueezeNet_1.1': {42: [0.9359, 0.94, 0.9912, 0.926, 0.966, 0.951, 0.917], 43: [0.9484, 0.9549, 0.9919, 0.92, 1.0, 0.964, 0.935], 44: [0.9375, 0.939, 0.993, 0.914, 0.966, 0.953, 0.924], 45: [0.9437, 0.9554, 0.9902, 0.939, 1.0, 0.956, 0.927], 46: [0.9391, 0.9393, 0.9949, 0.911, 0.966, 0.956, 0.924]},
    'SORT': {42: [0.9812, 0.9755, 0.9988, 0.973, 0.966, 0.988, 0.975], 43: [0.9531, 0.951, 0.9928, 0.929, 0.966, 0.966, 0.943], 44: [0.9633, 0.9532, 0.9966, 0.957, 0.929, 0.97, 0.958], 45: [0.9594, 0.9472, 0.9961, 0.936, 0.929, 0.971, 0.953], 46: [0.957, 0.9498, 0.9966, 0.961, 0.929, 0.965, 0.945]},
    'SORT-noSym': {42: [0.9742, 0.9601, 0.9983, 0.961, 0.929, 0.983, 0.968], 43: [0.9672, 0.9611, 0.9978, 0.938, 0.966, 0.977, 0.963], 44: [0.9641, 0.9524, 0.9948, 0.952, 0.929, 0.975, 0.954], 45: [0.968, 0.9635, 0.9964, 0.95, 0.966, 0.978, 0.961], 46: [0.9531, 0.9417, 0.994, 0.926, 0.929, 0.965, 0.947]},
    'SORT-noRoute': {42: [0.968, 0.9656, 0.9972, 0.961, 0.966, 0.976, 0.959], 43: [0.968, 0.9618, 0.9955, 0.939, 0.966, 0.977, 0.966], 44: [0.9648, 0.9535, 0.9959, 0.955, 0.929, 0.976, 0.954], 45: [0.9656, 0.965, 0.9966, 0.967, 0.966, 0.973, 0.955], 46: [0.9711, 0.9659, 0.999, 0.952, 0.966, 0.978, 0.968]},
    'SORT-noMoE': {42: [0.9703, 0.9646, 0.9979, 0.948, 0.966, 0.981, 0.964], 43: [0.9391, 0.9322, 0.9908, 0.922, 0.929, 0.955, 0.923], 44: [0.9688, 0.9559, 0.9944, 0.955, 0.929, 0.977, 0.963], 45: [0.9664, 0.9725, 0.9981, 0.958, 1.0, 0.972, 0.96], 46: [0.9375, 0.9383, 0.993, 0.909, 0.966, 0.95, 0.929]},
    'SORT-noOrd': {42: [0.968, 0.9655, 0.9977, 0.961, 0.966, 0.976, 0.959], 43: [0.9734, 0.9673, 0.9959, 0.952, 0.966, 0.982, 0.969], 44: [0.9523, 0.9545, 0.9947, 0.952, 0.966, 0.962, 0.938], 45: [0.9617, 0.9594, 0.9945, 0.948, 0.966, 0.972, 0.952], 46: [0.9742, 0.9608, 0.9981, 0.964, 0.929, 0.982, 0.968]},
    'SORT-StemOnly': {42: [0.9734, 0.9589, 0.9977, 0.954, 0.929, 0.98, 0.973], 43: [0.9664, 0.9544, 0.9969, 0.955, 0.929, 0.977, 0.957], 44: [0.9688, 0.955, 0.9974, 0.95, 0.929, 0.978, 0.964], 45: [0.9461, 0.9389, 0.996, 0.935, 0.929, 0.957, 0.935], 46: [0.9734, 0.9705, 0.9984, 0.97, 0.966, 0.979, 0.967]},
}
LOGGED_KEYS = ('acc', 'f1', 'auroc', 'F1|Mild', 'F1|Moderate', 'F1|Non', 'F1|VeryMild')


def logged_valid(a):
    return (a.source == 'hf' and a.mri_split == 'official' and not a.merge_moderate and abs(a.val_frac - 0.15) < 1e-9
            and a.split_seed == 42 and a.image_size == 224)


def logged_comparison(X, a, imported):
    """Seed-paired comparison of the proposed model with the v4 per-seed numbers that were NOT imported."""
    P = X['P']
    if X['task'] != 'mri' or P is None or not logged_valid(a):
        return None
    R = {r['Seed']: r['metrics'] for r in X['R'][P]}
    rows, tests = [], []
    for m, per in LOGGED_V4.items():
        if m in imported or m == P or m not in MRI_BASELINES + ('SORT',):
            continue
        seeds = [s for s in X['seeds'] if s in per and s in R]
        if len(seeds) < 2:
            continue
        rec = {'Model (v4 log)': m, 'seeds': len(seeds)}
        for j, key in ((0, 'acc'), (1, 'f1')):
            d = np.array([R[s][key] - per[s][j] for s in seeds])
            sd = d.std(ddof=1)
            tp = float(2 * sps.t.sf(abs(d.mean() / (sd / math.sqrt(len(d)))), len(d) - 1)) if sd > 0 else \
                (1.0 if d.mean() == 0 else 0.0)
            rec[f'{key} other %'] = pct(np.mean([per[s][j] for s in seeds]))
            rec[f'Δ{key} pp'] = pp(d.mean())
            rec[f'wins {key}'] = f'{int((d > 0).sum())}/{len(d)}'
            rec[f'p_{key}'] = tp
            rec[f'perm_{key}'] = sign_flip_p(d)
            tests.append((len(rows), key))
        rows.append(rec)
    if not rows:
        return None
    for key in ('acc', 'f1'):
        adj = holm([r[f'p_{key}'] for r in rows])
        for r, h in zip(rows, adj):
            r[f'p Holm ({key})'] = pfmt(h)
            r[f'p_{key}'] = pfmt(r[f'p_{key}'])
            r[f'perm_{key}'] = pfmt(r[f'perm_{key}'])
    df = pd.DataFrame(rows).rename(columns={'p_acc': 'p t (acc)', 'p_f1': 'p t (F1)', 'perm_acc': 'p sign-flip (acc)',
                                            'perm_f1': 'p sign-flip (F1)'})
    pcs = []
    for m, per in list(LOGGED_V4.items()) + [(P, None)]:
        if (m in imported and m != P) or (per is not None and m not in MRI_BASELINES + ('SORT',)):
            continue
        if per is None:
            vals = [[R[s][k] for k in LOGGED_KEYS[3:]] for s in X['seeds'] if s in R]
        else:
            vals = [per[s][3:] for s in X['seeds'] if s in per]
        if vals:
            v = np.array(vals)
            pcs.append({'Model': m, **{k.split('|')[1]: pmp(v[:, i].mean(), v[:, i].std(ddof=1) if len(v) > 1 else np.nan)
                                       for i, k in enumerate(LOGGED_KEYS[3:])}})
    return df, pd.DataFrame(pcs)


def verdict_lines(X, a):
    task, ov, P = X['task'], X['overall'], X['P']
    if not X['has_sort']:
        return ['The proposed model was not run for this task.']
    s = ov[P]
    L = [f"- **{P}**: accuracy {cip(*s['Acc'][:3])} %, macro-F1 {cip(*s['F1'][:3])} %, AUROC {pm(*s['AUROC'])}, "
         f"{f(s['Params'] / 1e6, '.2f')} M parameters ({f(s['Active'] / 1e6, '.2f')} M active), "
         f"{f(s['CPU_1thr_ms'], '.1f')} ms on 1 CPU thread."]
    bb = X['best_base']
    byb = {c['B']: c for c in X['comps'] if c['Metric'] == 'f1' and c['Family'].startswith('primary')}
    bya = {c['B']: c for c in X['comps'] if c['Metric'] == 'acc' and c['Family'].startswith('secondary')}
    for b in X['base']:
        c, ca = byb.get(b), bya.get(b)
        if c is None or ca is None:
            continue
        tag = ' (best baseline by validation F1)' if b == bb else ''
        lat = (f(ov[b]['CPU_1thr_ms'] / s['CPU_1thr_ms'], '.2f') if np.isfinite(s['CPU_1thr_ms']) and
               np.isfinite(ov[b]['CPU_1thr_ms']) else 'n/a')
        L.append(f"- vs **{b}**{tag}: ΔF1 {pp_ci(c['mean_diff'], c['hier_lo'], c['hier_hi'])} pp ({c['Effect']}), "
                 f"Δacc {pp_ci(ca['mean_diff'], ca['hier_lo'], ca['hier_hi'])} pp ({ca['Effect']}); parameters "
                 f"{f(ov[b]['Params'] / max(1, s['Params']), '.2f')}x {P}; latency {lat}x {P}.")
    beaten = [b for b in X['base'] if bya.get(b) and bya[b]['mean_diff'] > 0 and byb.get(b) and byb[b]['mean_diff'] > 0]
    reliable = [b for b in X['base'] if byb.get(b) and byb[b]['Effect'] == 'reliable' and byb[b]['mean_diff'] > 0]
    if X['base']:
        L.append(f"- Higher mean accuracy AND macro-F1 than {len(beaten)}/{len(X['base'])} baselines; a reliable "
                 f"macro-F1 gain (CI excludes 0 and Holm p < 0.05) over {reliable or 'none'}. Only reliable gains "
                 "should be claimed as 'outperforms' in the paper.")
    abl = [c for c in X['comps'] if c['Family'].startswith('ablation')]
    if abl:
        helps = [c['B'] for c in abl if c['Effect'] == 'reliable' and c['mean_diff'] > 0]
        hurts = [c['B'] for c in abl if c['Effect'] == 'reliable' and c['mean_diff'] < 0]
        neutral = [c['B'] for c in abl if c['Effect'] != 'reliable']
        L.append(f"- Ablations / controls: {P} is reliably better than {helps or 'none'}, reliably worse than "
                 f"{hurts or 'none'}, unresolved against {neutral or 'none'}.")
    if task == 'mri':
        hit = s['Acc'][0] >= 0.995
        L.append(f"- Accuracy ≥ 99.5% target: {P} mean {pct(s['Acc'][0])} % → **{'met' if hit else 'not met'}**"
                 + ('' if a.patient_mri else ' (image-level protocol: NOT a patient-level accuracy)') + '.')
    return L


def write_task_section(X, a):
    task, info = X['task'], X['info']
    L = [f"## {TASK_TITLE[task]}", '']
    if task == 'mri':
        prot = info.get('protocol', '')
        L.append(f"Data: {info.get('n_images')} images after the duplicate audit "
                 f"({info.get('n_exact_dup_removed', 0)} exact duplicates and {info.get('n_conflict_removed', 0)} "
                 f"label-conflicting copies removed; {info.get('n_near_links', 0)} near-duplicate links), "
                 f"{info.get('n_groups')} independent groups, protocol **{prot}**. Split: {info.get('split')}."
                 + (f" Official test images linked to training images: {info.get('official_test_images_linked_to_train')}."
                    if 'official_test_images_linked_to_train' in info else ''))
        if not a.patient_mri:
            L += ['', '> **Image-level warning.** These MRI data have no patient IDs. Slices of one person can sit in '
                  'both training and test sets, so accuracy is optimistic. It is comparable to published numbers on '
                  'this dataset, which mostly share the problem. It is not patient-level or clinical accuracy. For '
                  'patient-level evidence, run an OASIS-style folder with `--source dir --patient-regex`.']
    else:
        L.append(f"Data: {info.get('rows_with_label')} labelled visits from {info.get('n_patients')} patients "
                 f"(label = current diagnosis from `{info.get('label_source')}`), {info.get('n_features')} variables "
                 f"({', '.join(f'{k}: {v}' for k, v in sorted(info.get('families', {}).items()))}). Protocol "
                 f"**{info.get('protocol')}**; {info.get('split')}. Variables were chosen with training+validation "
                 f"patients only (coverage ≥ {a.tad_min_coverage}); identifiers, dates, visit codes, every `*_bl` "
                 "column and every diagnosis-derived column were excluded.")
        if task == 'tadpole_full':
            L += ['', '> The full feature set includes the cognitive tests (MMSE, CDR-SB, ADAS, RAVLT, FAQ, ...) used '
                  'in the ADNI diagnostic criteria. The task is therefore partly circular. Its numbers show an upper '
                  'bound, not biomarker-based diagnosis. Read them together with the biomarker-only task.']
    L += ['', f"Seeds: {', '.join(map(str, X['seeds']))} (one fixed test set; a different train/validation split and "
          f"initialisation per seed). Test set: {len(X['y'])} samples.", '']
    L += ['### Overall performance', '', md_table(X['t_overall']), '',
          'Accuracy and macro-F1 cells show mean over seeds with a hierarchical 95% bootstrap CI. The bootstrap '
          'resamples test groups (patients, or visual clusters when IDs are missing) and seeds. "Acc sd" = standard '
          'deviation over seeds. AUROC = one-vs-rest macro, mean ± sd over seeds. ECE and Brier measure calibration.',
          '', '### Efficiency and edge deployment', '', md_table(X['t_eff']), '',
          f'CPU = {cpu_name()}, batch 1, median of {a.edge_runs} runs in a fresh process (eager PyTorch). Active '
          'parameters count one routed expert per token. GFLOPs are measured on the executed (routed) graph.', '']
    L += ['### Per-class results (mean ± sd over seeds, %)', '']
    for lab, title in (('F1', 'F1 per class'), ('Recall', 'Class accuracy = recall = sensitivity'),
                       ('Precision', 'Precision (PPV)'), ('Specificity', 'Specificity'),
                       ('OvR_Accuracy', 'One-vs-rest accuracy ((TP + TN) / N)'), ('AUROC', 'AUROC (one-vs-rest)')):
        L += [f'**{title}**', '', md_table(X['t_pc'][lab]), '']
    if len(X['t_detail']):
        L += [f"**{X['P']} and the best baseline: every per-class metric with a hierarchical 95% CI**", '',
              md_table(X['t_detail']), '']
    if len(X['t_comp']):
        L += ['### Statistical comparisons', '', md_table(X['t_comp']), '',
              f"Δ = {X['P']} minus the other model, in percentage points, averaged over seeds paired by split. p values come "
              'from a paired t-test over seeds and an exact sign-flip permutation test (its smallest possible p with 5 '
              'seeds is 0.0625). Holm correction is applied within each family. **reliable** = CI excludes 0 and '
              'Holm p < 0.05; **suggestive** = CI excludes 0 only; **unresolved** = neither.', '']
    if len(X['t_pcc']):
        L += [f"**Per-class difference, {X['P']} − {X['best_base']}**", '', md_table(X['t_pcc']), '']
    if X.get('logged') is not None:
        lg, lpc = X['logged']
        L += ['### Comparison with the v4 baseline runs (per-seed numbers from the v4 log)', '', md_table(lg), '',
              'These baselines were not imported, so only their per-seed test numbers are available. Seeds are paired '
              'because the test set and every seed\'s train/validation split are identical between runs. p = paired '
              't-test over seeds; sign-flip p cannot go below 0.0625 with 5 seeds; Holm correction across models per '
              'metric. Hierarchical bootstrap CIs and McNemar tests need the v4 output folder (`--baseline-results`).',
              '', '**Per-class F1 (mean ± sd over seeds, %)**', '', md_table(lpc), '']
    fr = X['friedman']
    if fr:
        L += ['### Friedman test across all models (seeds as blocks)', '']
        for k in ('f1', 'acc'):
            r = fr[k]
            ranks = ', '.join(f'{m} {rk:.2f}' for m, rk in sorted(zip(r['models'], r['mean_rank']), key=lambda t: t[1]))
            L.append(f"- {METRIC_NAME[k]}: χ² = {f(r['chi2'], '.2f')}, p = {pfmt(r['p'])}; Nemenyi CD (α = 0.05) "
                     f"= {f(r['cd'], '.2f')}; mean ranks: {ranks}.")
        L.append('')
    if len(X['t_mc']):
        L += ['### Seed-ensemble McNemar tests', '', md_table(X['t_ens']), '', md_table(X['t_mc']), '',
              'Each model\'s probabilities are averaged over its seeds. The exact McNemar test then compares the two '
              'ensembles on the same test samples. This is a sample-level test and complements the seed-level tests.',
              '']
    L += ['### Diagnostics', '']
    for m, d in X['diag'].items():
        bits = []
        if 'route_jaccard' in d:
            bits.append(f"routing overlap of the deepest tokens between two inputs (Jaccard) {d['route_jaccard']:.2f} "
                        f"(random routing {f(d['route_jaccard_random'], '.2f')}, identical routing 1.00); same class "
                        f"{f(d['route_jaccard_within_class'], '.2f')} vs different class "
                        f"{f(d['route_jaccard_between_class'], '.2f')}")
        if 'route_all_dF1' in d:
            bits.append(f"routing switched off at inference (all tokens, all recursions): ΔF1 {pp(d['route_all_dF1'])} pp")
        if 'expert_util' in d:
            bits.append('routed-expert utilisation ' + ' / '.join(f'{u:.2f}' for u in d['expert_util']))
        if m == 'AXIS' and X['R'][m] and X['R'][m][0]['diag'].get('sym_beta') is not None:
            bs = np.mean([r['diag']['sym_beta'] for r in X['R'][m] if r['diag'].get('sym_beta') is not None], 0)
            bits.append('learned asymmetry weights beta of the final-exit attention ' + ', '.join(f'{b:+.3f}' for b in bs)
                        + ' (0 = asymmetry ignored, > 0 = attends to asymmetric regions)')
        if 'sym_gamma' in d:
            bits.append(f"symmetry branch scale |γ| = {d['sym_gamma']:.3f}")
        if 'bn_gap' in d and abs(d['bn_gap']) > 0.05:
            bits.append(f"**BatchNorm warning**: val F1 changes by {pp(d['bn_gap'])} pp with batch statistics "
                        "(running statistics may be miscalibrated)")
        if bits:
            L.append(f'- **{m}**: ' + '; '.join(bits) + '.')
    if X['P'] == 'SORT':
        L += ['', 'Routing overlap shows how input-specific the routing is. The mean depth is the same for every input, '
          'because the keep fractions are fixed. Only which tokens go deep varies. A value near 1.00 means the router '
          'learned a fixed spatial or variable prior. A value near the random level means routing changes from input '
          'to input. Higher overlap within a class than between classes means routing depends on the class. '
          '"Routing switched off" is an intervention at inference only: no retraining.', '']
    L.append('')
    if len(X.get('t_axis', [])):
        L += ['### AXIS inference modes (mean ± sd over seeds)', '', md_table(X['t_axis']), '',
              'Early exit: a slice stops at the stride-16 exit when that exit\'s confidence is at least tau. Tau is the '
              'smallest value that loses no validation accuracy or macro-F1, chosen per seed on validation only. '
              + (X.get('exit_notes') or ''), '']
    if len(X['t_ext']):
        L += ['### External set (never used for training or model selection)', '', md_table(X['t_ext']), '']
    L += ['### Reading', ''] + verdict_lines(X, a) + ['']
    L += ['Figures: ' + ', '.join(f'`{p.relative_to(Path(a.out))}`' for p in X.get('figures', [])), '']
    return L


def write_report(all_X, a, out, t_start, imported=None):
    L = ['# AXIS-Net study report', '',
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} · runtime {(time.time() - t_start) / 60:.0f} min · seeds "
         f"{', '.join(map(str, a.seed_list))} · bootstrap {a.bootstrap}", '',
         '**AXIS-Net** (Adaptive-eXit, Inter-hemispheric-Symmetry network) is the full ImageNet EfficientNet-B0 '
         f'(`{a.axis_backbone}`, the same weights as the B0 baseline) with two exits: stage {a.exit_stage} (stride 16) '
         'and the final stage. Each exit = the baseline GAP + linear head, plus a symmetry-aware attention-pooling '
         'branch whose output layer is zero-initialised, so the untrained AXIS equals the untrained baseline. '
         f'Training: label smoothing {a.label_smoothing}, stochastic depth {a.drop_path}, self-distillation (final exit '
         f'→ early exit, T = {a.kd_temp}, weight {a.kd_weight}; early-exit CE weight {a.exit_weight}), SAM rho '
         f'{a.sam_rho}, plus the shared recipe (AdamW, warm-up + cosine, EMA, class weights, augmentation, '
         f'{a.epochs} epochs, patience {a.patience}).', '']
    if imported:
        L += [f"Baseline runs imported from the v4 run (identical test set and per-seed splits verified): "
              f"{', '.join(imported)}.", '']
    L += ['## Headline', '']
    for X in all_X:
        if X['has_sort']:
            P = X['P']
            s = X['overall'][P]
            bb = X['best_base']
            L.append(f"- **{TASK_TITLE[X['task']]}**: {P} accuracy {pct(s['Acc'][0])} %, macro-F1 {pct(s['F1'][0])} % "
                     + (f"vs best baseline {bb} {pct(X['overall'][bb]['Acc'][0])} % / {pct(X['overall'][bb]['F1'][0])} %"
                        if bb else '')
                     + (' (image-level protocol)' if X['task'] == 'mri' and not a.patient_mri else ''))
    L.append('')
    for X in all_X:
        configure_task(X['task'], a.merge_moderate)
        L += write_task_section(X, a)
    L += ['## Protocol notes', '',
          '- Model selection uses validation data only: best epoch, exit rule, early-exit threshold, and the '
          '"best baseline". Each run touches the test set once.',
          '- AXIS uses the shared recipe of every v4 deep model plus its own training additions: label smoothing, '
          'stochastic depth, SAM and self-distillation. Run the control **B0-recipe** to show how much of any gain '
          'comes from the architecture and how much from the recipe. It is the plain B0 trained with the AXIS recipe. '
          'Reviewers will ask for it.',
          '- TTA results are secondary. The baselines were evaluated without TTA.',
          '- MRI: no horizontal flips (they would destroy the left-right information the symmetry term uses).',
          '- Research code; not for diagnosis.', '']
    (out / 'report.md').write_text('\n'.join(L))
    return out / 'report.md'


# ============================================================================= preparation / preflight
def prep_key(a, task):
    keys = (['source', 'manifest', 'data_dir', 'patient_regex', 'max_per_patient', 'merge_moderate', 'mri_split',
             'keep_cross_split_duplicates', 'near_bits', 'near_mse', 'near_min_std', 'image_size', 'external_dir',
             'external_manifest', 'external_patient_regex', 'external_max_per_patient']
            if task == 'mri' else ['tadpole_csv', 'tad_min_coverage', 'tad_max_features', 'tad_baseline_only'])
    keys += ['split_seed', 'val_frac', 'seed_list']
    blob = {k: getattr(a, k) for k in keys}
    if task != 'mri' and a.tadpole_csv and os.path.exists(a.tadpole_csv):
        st_ = os.stat(a.tadpole_csv)
        blob['csv_stat'] = [st_.st_size, int(st_.st_mtime)]
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def prepare_all(a, out):
    infos = {}
    if 'mri' in a.task_list:
        d = out / 'mri'
        kp = d / 'prep_key.txt'
        if kp.exists() and kp.read_text() == prep_key(a, 'mri') and (d / 'prepared.npz').exists():
            log('[mri] reusing prepared data (same data/split settings)')
            infos['mri'] = json.loads((d / 'data_info.json').read_text())
        else:
            _, _, infos['mri'] = prepare_mri(a, out)
            kp.write_text(prep_key(a, 'mri'))
    tads = [t for t in a.task_list if t.startswith('tadpole')]
    if tads:
        todo = []
        for t in tads:
            d = out / t
            kp = d / 'prep_key.txt'
            if kp.exists() and kp.read_text() == prep_key(a, t) and (d / 'prepared.npz').exists():
                log(f'[{t}] reusing prepared data')
                infos[t] = json.loads((d / 'data_info.json').read_text())
            else:
                todo.append(t)
        if todo:
            for t, (_, _, info) in prepare_tadpole(a, out, todo).items():
                infos[t] = info
                (out / t / 'prep_key.txt').write_text(prep_key(a, t))
    return infos


def preflight(a, out, infos):
    lines = ['# Preflight', '']
    for task in a.task_list:
        data, splits, ext = load_task(out, task, a)
        parts = splits[a.seed_list[0]]
        check_split(parts, data)
        lines += [f'## {TASK_TITLE[task]}', '', md_table(split_table(data, parts)),
                  '', '(cells: samples / independent groups; seed ' + str(a.seed_list[0]) + ')', '']
        info = infos[task]
        if task == 'mri':
            lines.append(f"protocol: {info.get('protocol')} | split: {info.get('split')}")
        else:
            lines.append(f"{info['n_features']} variables: " + ', '.join(f'{k} {v}' for k, v in sorted(
                info['families'].items())))
            lines.append('dropped as identifiers / leakage: ' + ', '.join(info['dropped_meta_leakage'][:60])
                         + (' ...' if len(info['dropped_meta_leakage']) > 60 else ''))
        ms = models_for(a, task)
        lines += ['', f'models ({len(ms)}): ' + ', '.join(ms), '']
    n_jobs = sum(len(models_for(a, t)) * len(a.seed_list) for t in a.task_list)
    lines.append(f'total training runs: {n_jobs}')
    txt = '\n'.join(lines)
    (out / 'preflight.md').write_text(txt)
    print(txt, flush=True)


def export_final(a, out, X):
    if not X['has_sort']:
        return None
    runs = X['R'][X['P']]
    best = max(runs, key=lambda r: (r['Val_MacroF1'], -r['Seed']))
    src = Path(best['checkpoint'])
    dst = out / X['task'] / f"final_{X['P']}.pt"
    if src.exists():
        dst.write_bytes(src.read_bytes())
    return dst, best['Seed']


def import_v4_runs(a, out, data, splits):
    """Copy the v4 runs of --import-models into this run after verifying that the test set and every seed's train and
    validation split contain exactly the same images (by uid) with the same labels. Test predictions are re-ordered to
    this run's test order. Returns (imported model names, {model: v4 checkpoint path of the first seed}, v4 edge rows)."""
    if not a.baseline_results:
        return [], {}, {}
    src = Path(a.baseline_results)
    prev = next((c for c in (src / 'mri', src, src / 'sort_results' / 'mri')
                 if (c / 'runs').is_dir() and (c / 'prepared.npz').exists() and (c / 'splits.npz').exists()), None)
    if prev is None:
        log(f'WARNING: --baseline-results {src}: no mri/runs + prepared.npz + splits.npz found -> nothing imported')
        return [], {}, {}
    z = np.load(prev / 'prepared.npz', allow_pickle=False)
    puid, plab = z['uid'], z['label'].astype(np.int64)
    try:
        psp = load_splits(prev / 'splits.npz', a.seed_list)
    except KeyError:
        log('WARNING: the v4 run does not contain every seed of this run -> nothing imported')
        return [], {}, {}
    pos = {u: i for i, u in enumerate(puid)}
    for s in a.seed_list:
        for k in ('train', 'val', 'test'):
            if set(puid[psp[s][k]]) != set(data.uid[splits[s][k]]):
                log(f'WARNING: seed {s} {k} split differs from the v4 run (different data / settings) -> nothing '
                    'imported; the comparison would not be paired')
                return [], {}, {}
    te = splits[a.seed_list[0]]['test']
    prev_te = psp[a.seed_list[0]]['test']
    where = {u: j for j, u in enumerate(puid[prev_te])}
    perm = np.array([where[u] for u in data.uid[te]])
    if not np.array_equal(plab[prev_te][perm], data.label[te]):
        log('WARNING: labels differ from the v4 run -> nothing imported')
        return [], {}, {}
    del pos
    imported, ckpts = [], {}
    for m in a.import_list:
        if m in a.mri_model_list:
            continue
        paths = [prev / 'runs' / f'{m}_seed{s}.json' for s in a.seed_list]
        if not all(p.exists() for p in paths):
            continue
        for s, p in zip(a.seed_list, paths):
            r = json.loads(p.read_text())
            r['test_pred'] = np.asarray(r['test_pred'])[perm].tolist()
            r['test_prob'] = np.asarray(r['test_prob'])[perm].tolist()
            r['imported_from'] = str(p)
            cp = prev / 'checkpoints' / f'{m}_seed{s}.pt'
            r['checkpoint'] = str(cp)
            dst = job_paths(out, 'mri', m, s)[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            write_json(dst, r)
        imported.append(m)
        cp0 = prev / 'checkpoints' / f'{m}_seed{a.seed_list[0]}.pt'
        if cp0.exists():
            ckpts[m] = cp0
    edge = {}
    if (prev / 'edge.json').exists():
        try:
            edge = {e['Model']: e for e in json.loads((prev / 'edge.json').read_text())}
        except (json.JSONDecodeError, KeyError, TypeError):
            edge = {}
    log(f'IMPORTED from the v4 run ({prev}): {imported or "nothing"}')
    return imported, ckpts, edge


# ============================================================================= self-test (synthetic data, CPU)
def _synth_brain(rng, stage, size, slice_k, asym):
    """Toy axial slice: skull ring, brain ellipse, two ventricles whose size and left-right asymmetry grow with
    the stage, plus noise. Stage: 0 normal .. 3 most severe."""
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1) * 2 - 1
    s = 0.85 + 0.05 * np.sin(slice_k)
    img = np.zeros((size, size))
    img[(xx / 0.8) ** 2 + (yy / 0.9) ** 2 < s] = 0.7
    img[((xx / 0.8) ** 2 + (yy / 0.9) ** 2 >= s) & ((xx / 0.86) ** 2 + (yy / 0.96) ** 2 < s + 0.12)] = 1.0
    r = 0.10 + 0.07 * stage
    for side, scale in ((-1, 1.0 + asym * stage), (1, 1.0)):
        img[((xx - side * 0.18) / (r * scale)) ** 2 + (yy / (2 * r)) ** 2 < 1] = 0.15
    img += rng.normal(0, 0.06, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def make_synth_mri(root, rng, size=96):
    stage_of = {'Non Demented': 0, 'Very Mild Demented': 1, 'Mild Demented': 2, 'Moderate Demented': 3}
    n_pat = {'Non Demented': 16, 'Very Mild Demented': 14, 'Mild Demented': 12, 'Moderate Demented': 8}
    pid = 0
    for cname, npat in n_pat.items():
        d = Path(root) / cname
        d.mkdir(parents=True, exist_ok=True)
        for _ in range(npat):
            pid += 1
            asym = rng.uniform(0.05, 0.25)
            for k in range(6):
                Image.fromarray(_synth_brain(rng, stage_of[cname] + rng.normal(0, 0.25), size, k, asym)).save(
                    d / f'OAS1_{pid:04d}_MR1_slice{k:03d}.png')
            if pid == 3:   # planted exact duplicate (same patient) and a cross-patient copy -> audit must catch both
                src = d / f'OAS1_{pid:04d}_MR1_slice000.png'
                (d / f'OAS1_{pid:04d}_MR1_slice900.png').write_bytes(src.read_bytes())
                (d / f'OAS1_{pid + 500:04d}_MR1_slice000.png').write_bytes(src.read_bytes())


def make_synth_tadpole(path, rng, n_pat=150):
    rows = []
    for rid in range(1, n_pat + 1):
        stage0 = rng.choice(3, p=[0.35, 0.4, 0.25])
        apoe = rng.choice(3, p=[0.55, 0.35, 0.1])
        age = rng.uniform(60, 88)
        sex = rng.choice(['Male', 'Female'])
        n_vis = rng.integers(1, 6)
        stage = stage0
        prev = None
        for v in range(n_vis):
            if v and stage < 2 and rng.random() < 0.15:
                stage += 1
            cur = ['NL', 'MCI', 'Dementia'][stage]
            dx = cur if prev in (None, cur) else f'{prev} to {cur}'
            if rng.random() < 0.05:
                dx = ''
            prev = cur
            sev = stage + rng.normal(0, 0.6)
            r = {'RID': rid, 'PTID': f'011_S_{rid:04d}', 'VISCODE': 'bl' if v == 0 else f'm{6 * v:02d}', 'D1': 1,
                 'D2': int(rng.random() < 0.3), 'SITE': rng.integers(1, 50), 'EXAMDATE': f'201{v}-0{1 + v}-15',
                 'DX_bl': ['CN', 'LMCI', 'AD'][stage0], 'DXCHANGE': stage + 1, 'DX': dx, 'AGE': round(age, 1),
                 'PTGENDER': sex, 'PTEDUCAT': rng.integers(8, 21), 'PTRACCAT': 'White', 'APOE4': apoe,
                 'CDRSB': max(0, 0.2 + 2.5 * sev + rng.normal(0, 0.5)), 'MMSE': min(30, 29 - 2.5 * sev + rng.normal(0, 1)),
                 'ADAS13': 8 + 7 * sev + rng.normal(0, 3), 'RAVLT_immediate': 45 - 6 * sev + rng.normal(0, 5),
                 'FAQ': max(0, 4 * sev + rng.normal(0, 2)),
                 'Hippocampus': 7500 - 700 * sev + rng.normal(0, 600), 'Ventricles': 30000 + 9000 * sev + rng.normal(0, 8000),
                 'WholeBrain': 1.05e6 - 2e4 * sev + rng.normal(0, 4e4), 'Entorhinal': 3800 - 300 * sev + rng.normal(0, 400),
                 'ICV': 1.5e6 + rng.normal(0, 1e5), 'FDG': 6.5 - 0.4 * sev + rng.normal(0, 0.5) if rng.random() < 0.7 else '',
                 'AV45': 1.0 + 0.15 * sev + 0.1 * apoe + rng.normal(0, 0.1) if rng.random() < 0.5 else '',
                 'Month_bl': 6 * v, 'M': 6 * v, 'Years_bl': v / 2, 'MMSE_bl': 29, 'Ventricles_bl': 30000,
                 'FSVERSION': 'Cross-Sectional FreeSurfer (5.1)', 'IMAGEUID_UCSFFSX_11_02_15_UCSFFSX51_08_01_16': 1000 + rid * 10 + v,
                 'update_stamp_UCSFFSX_11_02_15_UCSFFSX51_08_01_16': '2016-01-01 00:00:00.0'}
            ab = 1400 - 350 * sev + rng.normal(0, 200)
            r['ABETA_UPENNBIOMK9_04_19_17'] = ('>1700' if ab > 1700 else f'{ab:.1f}') if rng.random() < 0.4 else ''
            pt = 15 + 8 * sev + rng.normal(0, 5)
            r['PTAU_UPENNBIOMK9_04_19_17'] = ('<8' if pt < 8 else f'{pt:.2f}') if rng.random() < 0.4 else ''
            r['TAU_UPENNBIOMK9_04_19_17'] = f'{200 + 60 * sev + rng.normal(0, 40):.1f}' if rng.random() < 0.4 else ' '
            for j in range(12):
                val = 2000 + 50 * j - (40 + 5 * j) * sev + rng.normal(0, 80)
                r[f'ST{j + 10}SV_UCSFFSX_11_02_15_UCSFFSX51_08_01_16'] = (-4 if rng.random() < 0.1 else
                                                                         (' ' if rng.random() < 0.05 else round(val, 1)))
            r['ST99XX_UCSFFSX_11_02_15_UCSFFSX51_08_01_16'] = '' if rng.random() < 0.9 else 1.0   # low coverage
            rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)


def unit_tests():
    from sklearn.metrics import precision_recall_fscore_support, matthews_corrcoef, cohen_kappa_score, accuracy_score
    rng = np.random.default_rng(0)
    configure_task('mri')
    y = rng.integers(0, NC, 400)
    pr = np.where(rng.random(400) < 0.7, y, rng.integers(0, NC, 400))
    m = cm_metrics(confusion_np(y, pr))
    P, Rr, F1, _ = precision_recall_fscore_support(y, pr, labels=list(range(NC)), zero_division=0)
    for k, c in enumerate(CLASSES):
        s = short_cls(c)
        assert abs(m[f'P|{s}'] - P[k]) < 1e-9 and abs(m[f'R|{s}'] - Rr[k]) < 1e-9 and abs(m[f'F1|{s}'] - F1[k]) < 1e-9
        tn = ((y != k) & (pr != k)).sum()
        assert abs(m[f'S|{s}'] - tn / (y != k).sum()) < 1e-9
        assert abs(m[f'OA|{s}'] - ((y == k) == (pr == k)).mean()) < 1e-9
    assert abs(m['f1'] - F1.mean()) < 1e-9 and abs(m['acc'] - accuracy_score(y, pr)) < 1e-9
    assert abs(m['mcc'] - matthews_corrcoef(y, pr)) < 1e-9 and abs(m['kappa'] - cohen_kappa_score(y, pr)) < 1e-9
    assert abs(m['qwk'] - cohen_kappa_score(ORD_RANK[y], ORD_RANK[pr], weights='quadratic')) < 1e-9
    st = Stats(y, np.arange(400) // 2, {'A': np.vstack([pr, pr]), 'B': np.vstack([pr, y])}, 300, 0)
    c = st.compare('A', 'A')
    assert c['mean_diff'] == 0 and c['hier_lo'] == 0 and c['hier_hi'] == 0
    mu, lo, hi, _ = st.ci('A', 'f1')
    assert lo <= mu <= hi
    assert st.compare('B', 'A')['mean_diff'] > 0
    # routing core: gather/scatter == explicit per-sample loop; keep=1 == force_all
    torch.manual_seed(0)
    core = RecursiveCore(16, 2, [1.0, 0.5], 'moe', 16, 3).eval()
    x = torch.randn(3, 9, 16)
    with torch.no_grad():
        outp = core(x)
        h0 = x + core.step[0]
        x1 = x + core.blocks[0].delta(h0)
        ref = []
        for b in range(3):
            s = core.routers[0](x1[b, 1:]).squeeze(-1)
            top_s, idx = s.topk(4)
            hs = torch.cat([x1[b:b + 1, :1], x1[b:b + 1, 1:][:, idx]], 1) + core.step[1]
            dl = core.blocks[0].delta(hs)[0]
            xb = x1[b].clone()
            xb[0] += dl[0]
            xb[1 + idx] += torch.sigmoid(top_s).unsqueeze(-1) * dl[1:]
            ref.append(xb)
        assert torch.allclose(outp, torch.stack(ref), atol=1e-5), 'routed recursion mismatch'
    moe = MoEFFN(8, 8, 3).eval()
    z = torch.randn(20, 8)
    with torch.no_grad():
        pr_ = torch.softmax(moe.gate(z), -1)
        tp, ti = pr_.max(-1)
        ref = torch.stack([moe.shared(z[i]) + tp[i] * moe.experts[int(ti[i])](z[i]) for i in range(20)])
        assert torch.allclose(moe(z), ref, atol=1e-5), 'MoE dispatch mismatch'
    cfg = {'sort_stem': 'efficientnet_b0', 'sort_dim': 32, 'sort_tab_dim': 16, 'sort_heads': 4, 'keep': [1.0, 0.5, 0.25],
           'sort_experts': 4, 'image_size': 64}
    a_, b_ = build_model('mri', 'SORT', cfg, {}, False), build_model('mri', 'SORT-noMoE', cfg, {}, False)
    dev = abs(param_count(a_) - param_count(b_)) / param_count(a_)
    assert dev < 0.01, f'noMoE control not parameter-matched ({dev:.3%})'
    assert active_params(a_) < param_count(a_)
    # TADPOLE parsing and leakage filters
    assert [tad_label(v) for v in ('NL', 'MCI', 'Dementia', 'MCI to Dementia', 'NL to MCI', 'Dementia to MCI', '', 'nan')] \
        == [0, 1, 2, 2, 1, 1, -1, -1]
    v, ok = tad_numeric(pd.Series(['>1700', '<8', ' ', '-4', '12.5', '']))
    assert ok == 1.0 and v[0] == 1700 and v[1] == 8 and np.isnan(v[2]) and np.isnan(v[3]) and v[4] == 12.5
    for col in ('DX', 'DX_bl', 'DXCHANGE', 'RID', 'VISCODE', 'EXAMDATE', 'Month_bl', 'M', 'Years_bl', 'MMSE_bl',
                'IMAGEUID_UCSFFSX_11_02_15', 'update_stamp_x', 'PTRACCAT', 'FSVERSION', 'SITE', 'D2'):
        assert META_PAT.search(col), f'{col} must be excluded'
    for col in ('Hippocampus', 'ABETA_UPENNBIOMK9_04_19_17', 'ST10SV_UCSFFSX_11_02_15_UCSFFSX51_08_01_16', 'AGE', 'APOE4'):
        assert not META_PAT.search(col) and tad_family(col) != 'cognitive', col
    for col in ('CDRSB', 'MMSE', 'ADAS13', 'RAVLT_immediate', 'FAQ', 'MOCA', 'EcogPtMem'):
        assert tad_family(col) == 'cognitive', col
    # AXIS: zero-initialised attention branch -> each exit equals its GAP + linear head at initialisation
    cfg_ax = dict(cfg, axis_backbone='efficientnet_b0', exit_stage=4, drop_path=0.1, attn_queries=4)
    ax = build_model('mri', 'AXIS', cfg_ax, {}, False).eval()
    xx = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        full = ax(xx)
        f = ax.stem(xx)
        for b in ax.blocks:
            f = b(f)
        g = ax.tail(f)
        assert torch.allclose(full, ax.h2.fc_gap(g.mean((2, 3))), atol=1e-5), 'AXIS final exit != GAP head at init'
        l1_full = ax._exits[0]
        ax.exit_tau = 0.0                       # always exit
        e1 = ax(xx[:1])
        assert ax.exited and torch.allclose(e1, l1_full[:1], atol=1e-5), 'early exit output mismatch'
        ax.exit_tau = 2.0                       # never exit
        assert torch.allclose(ax(xx[:1]), full[:1], atol=1e-5) and not ax.exited
        ax.exit_tau = None
        ax.combine = 'mean'
        pm_ = torch.softmax(ax(xx), -1)
        ref = (torch.softmax(ax._exits[0], -1) + torch.softmax(ax._exits[1], -1)) / 2
        assert torch.allclose(pm_, ref, atol=1e-5)
    b0r = build_model('mri', 'B0-recipe', cfg_ax, {}, False)
    assert b0r.h1 is None and not b0r.h2.attn
    # SAM: weights restored exactly, gradients come from the perturbed point
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(5, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))
    opt_ = torch.optim.SGD(net.parameters(), lr=0.1)
    sc_ = torch.amp.GradScaler('cuda', enabled=False)
    xb, yb = torch.randn(16, 5), torch.randint(0, 3, (16,))

    def fl():
        return F.cross_entropy(net(xb), yb)
    w0 = [p.detach().clone() for p in net.parameters()]
    rm0 = net[1].running_mean.clone()
    sc_.scale(fl()).backward()
    g0 = [p.grad.clone() for p in net.parameters()]
    sam_perturb_and_reforward(net, opt_, sc_, 0.05, fl)
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), w0)), 'SAM did not restore the weights'
    assert any(not torch.allclose(p.grad, q) for p, q in zip(net.parameters(), g0)), 'SAM gradient not recomputed'
    assert torch.allclose(net[1].running_mean, rm0 * 0.9 + 0.1 * xb.mm(net[0].weight.t()).add(net[0].bias).mean(0),
                          atol=1e-5), 'SAM second pass must not update BN statistics'
    # logged fallback table
    Xf = {'task': 'mri', 'P': 'AXIS', 'seeds': [42, 43, 44, 45, 46],
          'R': {'AXIS': [{'Seed': s_, 'metrics': {'acc': 0.99, 'f1': 0.985, 'F1|Mild': 0.98, 'F1|Moderate': 0.97,
                                                       'F1|Non': 0.99, 'F1|VeryMild': 0.98}} for s_ in range(42, 47)]}}
    a_l = parse_args(['--seeds', '42,43,44,45,46'])
    lg = logged_comparison(Xf, a_l, imported=['TinyViT_5M'])
    assert lg is not None and 'TinyViT_5M' not in lg[0]['Model (v4 log)'].tolist() and len(lg[0]) == 4
    t = build_model('mri', 'TinyViT_5M', cfg, {}, False).eval()
    with torch.no_grad():
        assert t(torch.randn(1, 3, 224, 224)).shape == (1, 4)
    log('unit tests passed')


def self_test(a0):
    unit_tests()
    sd = Path(tempfile.mkdtemp(prefix='axis_selftest_'))
    rng = np.random.default_rng(1)
    make_synth_mri(sd / 'mri', rng)
    make_synth_tadpole(sd / 'TADPOLE_D1_D2.csv', rng)
    common = ['--source', 'dir', '--data-dir', str(sd / 'mri'), '--patient-regex', r'(OAS1_\d+)', '--image-size', '64',
              '--epochs', '2', '--seeds', '42,43', '--bootstrap', '200', '--no-pretrained', '--edge-runs', '5',
              '--sort-dim', '32', '--parallel', '2']
    # 1) a "v4-style" run of baselines + SORT (stands in for the user's earlier Kaggle run)
    main(parse_args(common + ['--mri-models', 'EfficientNet_B0,SqueezeNet_1.1,SORT', '--out', str(sd / 'v4')]))
    # 2) the AXIS run that imports them (+ one control) and a TADPOLE regression check
    ax_args = common + ['--mri-models', 'AXIS,B0-recipe', '--baseline-results', str(sd / 'v4'),
                        '--out', str(sd / 'axis')]
    main(parse_args(ax_args))
    log('self-test: second invocation must resume every run')
    main(parse_args(ax_args))
    rep = (sd / 'axis' / 'report.md').read_text()
    for must in ('Per-class results', 'Class accuracy = recall', 'Friedman', 'McNemar', 'AXIS − ', 'AXIS inference modes',
                 'EfficientNet_B0', 'previous', 'Baseline runs imported'):
        assert must in rep, must
    r42 = json.loads((sd / 'axis' / 'mri' / 'runs' / 'AXIS_seed42.json').read_text())
    assert 'exit' in r42['diag'] and 'tta' in r42['diag']
    imp = json.loads((sd / 'axis' / 'mri' / 'runs' / 'EfficientNet_B0_seed42.json').read_text())
    orig = json.loads((sd / 'v4' / 'mri' / 'runs' / 'EfficientNet_B0_seed42.json').read_text())
    assert imp['test_pred'] == orig['test_pred'], 'import changed the predictions (test order should be identical)'
    # 3) a mismatching split must refuse the import
    bad = common + ['--mri-models', 'AXIS', '--baseline-results', str(sd / 'v4'), '--out', str(sd / 'axis_bad'),
                    '--val-frac', '0.25', '--skip-edge']
    main(parse_args(bad))
    assert 'Baseline runs imported' not in (sd / 'axis_bad' / 'report.md').read_text()
    # 4) TADPOLE path still works (regression check, two quick models)
    main(parse_args(['--tasks', 'tadpole_bio', '--tadpole-csv', str(sd / 'TADPOLE_D1_D2.csv'), '--seeds', '42,43',
                     '--tab-epochs', '3', '--bootstrap', '200', '--tab-models', 'LogReg,SORT', '--sort-tab-dim', '32',
                     '--tad-min-coverage', '0.3', '--skip-edge', '--parallel', '1', '--out', str(sd / 'tad')]))
    # 5) official-split path (HF-style uids, no patient IDs), preparation only
    def fake_sources(spec):
        r2 = np.random.default_rng(5)
        for sp, n in (('train', 160), ('test', 40)):
            for i in range(n):
                lab = i % 4
                yield f'{sp}_{i:05d}', to_scheme(lab), None, Image.fromarray(
                    _synth_brain(r2, [2, 3, 0, 1][lab], 64, i, 0.1))
    g = globals()
    real = g['iter_sources']
    g['iter_sources'] = fake_sources
    try:
        main(parse_args(['--seeds', '42,43', '--out', str(sd / 'out_hf'), '--preflight-only', '--image-size', '64']))
    finally:
        g['iter_sources'] = real
    sp = load_splits(sd / 'out_hf' / 'mri' / 'splits.npz', [42, 43])
    d2 = Data.load(sd / 'out_hf' / 'mri' / 'prepared.npz')
    assert all(u.startswith('test_') for u in d2.uid[sp[42]['test']]) and \
        not any(u.startswith('test_') for u in d2.uid[sp[42]['train']])
    log(f'SELF-TEST PASSED (outputs in {sd})')
    return sd


# ============================================================================= main
def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.worker:
        worker_main(a, out)
        return
    if a.self_test:
        self_test(a)
        return
    _LOG['fh'] = open(out / 'main.log', 'a')
    t0 = time.time()
    dev = (f'{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'CPU')
    log(f'AXIS study | tasks {a.task_list} | seeds {a.seed_list} | device {dev} | out {out}')
    for t in a.task_list:
        log(f'  {t}: {", ".join(models_for(a, t))}')
    if any(t.startswith('tadpole') for t in a.task_list) and 'XGBoost' in a.tab_model_list and \
            importlib.util.find_spec('xgboost') is None:
        log('  (XGBoost not installed -> skipped)')
    infos = prepare_all(a, out)
    preflight(a, out, infos)
    if a.preflight_only:
        return
    state = MainState(a, out)
    jobs = [(t, m, s) for t in a.task_list for m in models_for(a, t) for s in a.seed_list]
    run_jobs(state, jobs, 'training')
    all_X, imported = [], []
    for t in a.task_list:
        data, splits, _ = load_task(out, t, a)
        trained = models_for(a, t)
        ckpts, prev_edge = {}, {}
        if t == 'mri':
            imported, ckpts, prev_edge = import_v4_runs(a, out, data, splits)
            configure_task(t, a.merge_moderate)
        ms = [m for m in imported if not is_sort(m)] + trained + [m for m in imported if is_sort(m)]
        edge = []
        if not a.skip_edge:
            for m in ms:
                try:
                    if m in imported and m not in ckpts:
                        if m in prev_edge:
                            edge.append(dict(prev_edge[m], note='from the v4 run (no checkpoint available)'))
                        continue
                    edge.append(edge_benchmark(a, out, t, m, data, splits[a.seed_list[0]]['test'], ckpt=ckpts.get(m)))
                except Exception as e:  # noqa: BLE001
                    log(f'  edge benchmark failed for {t}/{m}: {e}')
            write_json(out / t / 'edge.json', edge)
        configure_task(t, a.merge_moderate)
        X = analyse_task(a, out, t, ms, data, splits, infos[t], edge)
        X['logged'] = logged_comparison(X, a, imported) if t == 'mri' else None
        fin = export_final(a, out, X)
        if fin:
            log(f"[{t}] final {X['P']} weights (best validation seed {fin[1]}) -> {fin[0]}")
        all_X.append(X)
    rp = write_report(all_X, a, out, t0, imported)
    log(f'REPORT: {rp}')
    for X in all_X:
        if X['has_sort']:
            P = X['P']
            s = X['overall'][P]
            log(f"  {X['task']}: {P} acc {pct(s['Acc'][0])}% F1 {pct(s['F1'][0])}% | per-class F1 " + ', '.join(
                f"{short_cls(c)} {pct(v)}" for c, v in zip(CLASSES_OF(X), [
                    X['st'].ci(P, 'F1|' + short_cls(c))[0] for c in CLASSES_OF(X)])))
            if X['best_base']:
                b = X['overall'][X['best_base']]
                log(f"     best baseline {X['best_base']}: acc {pct(b['Acc'][0])}% F1 {pct(b['F1'][0])}%")


def CLASSES_OF(X):
    configure_task(X['task'], MERGE)
    return CLASSES


if __name__ == '__main__':
    main(parse_args())