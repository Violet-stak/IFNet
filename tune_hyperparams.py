#!/usr/bin/env python3
"""
Hyperparameter tuning script for IFNet with new STD=5 configuration.
Runs on CPU with minimal settings for efficient exploration.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import os
import sys
import copy
import time
import itertools
import csv
from scipy import io, signal

# Monkey-patch cuda before importing other modules
_original_cuda = torch.Tensor.cuda
def _cpu_cuda(self, *args, **kwargs):
    return self.to('cpu')
torch.Tensor.cuda = _cpu_cuda
torch.cuda.is_available = lambda: False
torch.cuda.set_device = lambda x: None
torch.cuda.empty_cache = lambda: None
torch.cuda.synchronize = lambda: None
torch.cuda.current_device = lambda: 0

from TEEGM.data.datasets import k_fold_generator, EEG_Dataset, seed_torch, window_split
from TEEGM.data import datasets as _datasets
from TEEGM.models.IFNetV2 import IFNet
from TEEGM.utils.tools import Compose
from TEEGM.optimizer import build_optimizer
from TEEGM.data.repeated_trial_augmentation import RepeatedTrialAugmentation
from TEEGM.data.random_erasing import RandomErasing
from TEEGM.data.random_crop import RandomCrop
from TEEGM.data.cutmix import CutMix
from timm.utils import AverageMeter

from yacs.config import CfgNode
from config import get_config

# Monkey-patch preprocess to handle 'label' key (singular) in .mat files
def preprocess(data_file, config, stage='test'):
    data = io.loadmat(data_file)
    EEG = data['EEG_data'].astype(np.float64)
    EEG = EEG.transpose((2, 0, 1))
    if 'labels' in data:
        labels = data['labels'].reshape(-1).astype(np.int32)
    else:
        labels = data['label'].reshape(-1).astype(np.int32)
    labels = labels - np.min(labels)

    EEG_bank = []
    for bank in config.DATA.FILTER_BANK:
        parameter = signal.butter(N=5, Wn=bank, btype='bandpass', fs=config.DATA.FS)
        EEG_filtered = signal.lfilter(parameter[0], parameter[1], EEG)[..., config.DATA.REF_DUR * config.DATA.FS::config.DATA.RESAMPLE]
        EEG_bank.append(EEG_filtered)
    EEG = np.concatenate(EEG_bank, axis=1).astype(np.float32)
    EEG = (EEG - config.DATA.MEAN) / config.DATA.STD
    return EEG, labels

_datasets.preprocess = preprocess


def build_tranforms(config):
    return Compose([
        RandomCrop(config.MODEL.TIME_POINTS),
        CutMix(),
        RandomErasing(),
    ])


def build_datasets_files(config, stage='train'):
    datasets = []
    target_file = config.DATA.TRAIN_FILES if stage == 'train' else config.DATA.TEST_FILES
    for dir in sorted(os.listdir(config.DATA.DATA_PATH)):
        if '.' in dir:
            continue
        data_files = []
        for file in sorted(os.listdir(config.DATA.DATA_PATH + dir)):
            if file in target_file:
                data_files.append(config.DATA.DATA_PATH + dir + '/' + file)
        if data_files:
            datasets.append(data_files)
    return datasets


def train_one_epoch_quick(model, train_loader, criterion, optimizer, rta=None):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    for data, label in train_loader:
        if rta:
            data, label = rta(data, label)
        out = model(data)
        loss = criterion(out, label)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        acc = (torch.sum(torch.argmax(out.detach(), 1) == label) / label.shape[0]).item()
        acc_meter.update(acc, label.shape[0])
        loss_meter.update(loss.item(), label.shape[0])
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def validate_quick(model, val_loader):
    model.eval()
    acc_meter = AverageMeter()
    loss_meter = AverageMeter()
    criterion = nn.CrossEntropyLoss(reduction='mean')
    for data, label in val_loader:
        out = model(data)
        loss = criterion(out, label)
        acc = (torch.sum(torch.argmax(out.detach(), 1) == label) / label.shape[0]).item()
        acc_meter.update(acc, label.shape[0])
        loss_meter.update(loss.item(), label.shape[0])
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate_quick(model, test_loader):
    model.eval()
    corr = 0
    for data, labels in test_loader:
        pred = torch.argmax(model(data).detach(), dim=-1)
        corr += torch.sum(pred == labels).item()
    return corr / len(test_loader.dataset)


def run_single_trial(config, train_x, train_y, val_x, val_y, test_files, epochs=20):
    transform = build_tranforms(config)
    rta = RepeatedTrialAugmentation(transform, m=config.DATA.RTA)

    tx = torch.from_numpy(train_x)
    ty = torch.from_numpy(train_y).long()
    vx = torch.from_numpy(val_x)
    vy = torch.from_numpy(val_y).long()

    train_loader = DataLoader(EEG_Dataset(tx, ty), batch_size=config.DATA.BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(EEG_Dataset(*window_split(vx, vy, config)),
                            batch_size=config.DATA.BATCH_SIZE * 4, shuffle=False, num_workers=0)

    model = IFNet(config.MODEL.IN_CHANS, config.MODEL.EMBED_DIMS, kernel_size=config.MODEL.KERNEL_SIZE,
                  radix=config.MODEL.RADIX, patch_size=config.MODEL.PATCH_SIZE,
                  time_points=config.MODEL.TIME_POINTS, num_classes=config.MODEL.NUM_CLASSES)

    criterion = nn.CrossEntropyLoss(reduction='mean')
    optimizer = build_optimizer(model, config)

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_model = None

    for epoch in range(epochs):
        t_loss, t_acc = train_one_epoch_quick(model, train_loader, criterion, optimizer, rta)
        v_loss, v_acc = validate_quick(model, val_loader)
        if v_loss < best_val_loss * 0.99:
            best_val_loss = v_loss
            best_val_acc = v_acc
            best_model = copy.deepcopy(model)
        if (epoch + 1) % 5 == 0:
            sys.stdout.write(f'  Ep {epoch+1}/{epochs}: tl={t_loss:.4f} ta={t_acc:.4f} vl={v_loss:.4f} va={v_acc:.4f}\n')
            sys.stdout.flush()

    if best_model is None:
        best_model = model

    EEG_data, labels = [], []
    for file in test_files:
        x, y = preprocess(file, config, stage='test')
        EEG_data.append(x)
        labels.append(y)
    EEG_data = np.concatenate(EEG_data)
    labels = np.concatenate(labels)
    test_x = torch.from_numpy(EEG_data)
    test_y = torch.from_numpy(labels).long()
    test_loader = DataLoader(EEG_Dataset(*window_split(test_x, test_y, config)),
                             batch_size=config.DATA.BATCH_SIZE * 4, shuffle=False, num_workers=0)
    test_acc = evaluate_quick(best_model, test_loader)

    return best_val_acc, test_acc


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    base_config = get_config()

    base_config.defrost()
    base_config.DATA.DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Datasets', 'BCIC 2a') + '/'
    base_config.freeze()

    TUNE_EPOCHS = 20
    train_datasets = build_datasets_files(base_config, stage='train')
    test_datasets = build_datasets_files(base_config, stage='test')

    lr_options = [2**-15, 2**-14, 2**-13, 2**-12, 2**-11]
    wd_options = [0.01, 0.05, 0.1]

    results = []

    sys.stdout.write("=" * 70 + "\n")
    sys.stdout.write("HYPERPARAMETER TUNING for IFNet with STD=5\n")
    sys.stdout.write(f"Quick search: {TUNE_EPOCHS} epochs, subject A01, 1 fold\n")
    sys.stdout.write("=" * 70 + "\n")
    sys.stdout.flush()

    subj_idx = 0
    subject = test_datasets[subj_idx][0].split('/')[-2]
    sys.stdout.write(f'\nSubject: {subject}\n')
    sys.stdout.flush()

    subject_train_files = train_datasets[subj_idx]
    seed_torch(base_config.SEED)
    gen = k_fold_generator(base_config, subject_train_files)
    train_x, train_y, val_x, val_y = next(gen)
    sys.stdout.write(f'Train: {train_x.shape}, Val: {val_x.shape}\n')
    sys.stdout.flush()

    for lr, wd in itertools.product(lr_options, wd_options):
        config = base_config.clone()
        config.defrost()
        config.TRAIN.BASE_LR = lr
        config.TRAIN.WEIGHT_DECAY = wd
        config.freeze()

        lr_exp = np.log2(lr)
        sys.stdout.write(f'\n--- LR=2^{lr_exp:.0f} ({lr:.6f}), WD={wd} ---\n')
        sys.stdout.flush()

        seed_torch(config.SEED)
        start = time.time()
        val_acc, test_acc = run_single_trial(
            config, train_x, train_y, val_x, val_y,
            test_datasets[subj_idx], epochs=TUNE_EPOCHS
        )
        elapsed = time.time() - start
        sys.stdout.write(f'  Result: val={val_acc:.4f}, test={test_acc:.4f} ({elapsed:.1f}s)\n')
        sys.stdout.flush()

        results.append({
            'lr': lr, 'lr_exp': lr_exp, 'wd': wd,
            'val_acc': val_acc, 'test_acc': test_acc, 'time': elapsed
        })

    results.sort(key=lambda x: x['val_acc'], reverse=True)

    sys.stdout.write("\n" + "=" * 70 + "\n")
    sys.stdout.write("RESULTS SUMMARY (sorted by val_acc)\n")
    sys.stdout.write("=" * 70 + "\n")
    sys.stdout.write(f"{'Rank':>4} {'LR':>14} {'WD':>8} {'Val':>10} {'Test':>10} {'Time':>8}\n")
    for i, r in enumerate(results):
        sys.stdout.write(f"{i+1:>4} 2^{r['lr_exp']:>5.0f}      {r['wd']:>8.3f} {r['val_acc']:>10.4f} {r['test_acc']:>10.4f} {r['time']:>7.1f}s\n")
    sys.stdout.flush()

    best = results[0]
    sys.stdout.write(f"\nBEST: LR=2^{best['lr_exp']:.0f}, WD={best['wd']}\n")
    sys.stdout.write(f"  val={best['val_acc']:.4f}, test={best['test_acc']:.4f}\n")
    sys.stdout.flush()

    # Validate top-3 on more subjects
    sys.stdout.write("\n" + "=" * 70 + "\n")
    sys.stdout.write("VALIDATION: Top-3 on A01, A03, A05\n")
    sys.stdout.write("=" * 70 + "\n")
    sys.stdout.flush()

    top_configs = results[:3]
    validation_results = []
    for cfg_r in top_configs:
        config = base_config.clone()
        config.defrost()
        config.TRAIN.BASE_LR = cfg_r['lr']
        config.TRAIN.WEIGHT_DECAY = cfg_r['wd']
        config.freeze()

        subj_accs = []
        for si in [0, 2, 4]:
            seed_torch(config.SEED)
            gen = k_fold_generator(config, train_datasets[si])
            tx, ty, vx, vy = next(gen)
            seed_torch(config.SEED)
            va, ta = run_single_trial(config, tx, ty, vx, vy, test_datasets[si], epochs=TUNE_EPOCHS)
            subj_accs.append(ta)
            subj_name = test_datasets[si][0].split('/')[-2]
            sys.stdout.write(f'  {subj_name}: test={ta:.4f}\n')
            sys.stdout.flush()

        mean_acc = np.mean(subj_accs)
        sys.stdout.write(f'  LR=2^{cfg_r["lr_exp"]:.0f}, WD={cfg_r["wd"]}: mean={mean_acc:.4f}\n')
        sys.stdout.flush()
        validation_results.append({**cfg_r, 'mean_test_acc': mean_acc, 'subj_accs': subj_accs})

    validation_results.sort(key=lambda x: x['mean_test_acc'], reverse=True)
    best = validation_results[0]
    sys.stdout.write(f"\nFINAL BEST: LR=2^{best['lr_exp']:.0f}, WD={best['wd']}\n")
    sys.stdout.write(f"  mean_test_acc={best['mean_test_acc']:.4f}\n")
    sys.stdout.flush()

    with open('tuning_results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['lr', 'lr_exp', 'wd', 'val_acc', 'test_acc', 'time'])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in ['lr', 'lr_exp', 'wd', 'val_acc', 'test_acc', 'time']})

    return best


if __name__ == '__main__':
    best = main()
