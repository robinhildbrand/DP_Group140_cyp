"""Atom-JEPA with a configurable adaptation depth (Direction B).

Four knobs, all inert at their defaults: `unfreeze_blocks` (how much of the encoder may
move), `llrd` (per-depth learning-rate decay), `probe_epochs` (LP-FT) and `l2sp` (drift
penalty). Parameters are grouped by depth: 0 is the atom and edge input path, 1..8 the
transformer blocks, 9 the output norm.

With every knob off this trains like models/atom_jepa.py with freeze_encoder=false, and
unfreeze_blocks=0 reproduces freeze_encoder=true.
"""
import re

import torch
from torch import nn
from torch.utils.data import DataLoader
from atom_jepa import AtomJEPA
from atom_jepa.checkpoint import load_pretrained_encoder
from models.atom_jepa import Conformers
from models.atom_jepa_cached import AttentionPool, ScalarMix
from models.readouts import build_readout
from models.targets import with_interval


def depth_of(name, num_blocks):
    """0 for the input path, 1..num_blocks for the blocks, num_blocks + 1 for the norm.

    Unknown names raise rather than landing at depth 0, so a rename in the atom-jepa
    package fails here instead of silently giving those weights the wrong rate."""
    block = re.match(r'body\.blocks\.(\d+)\.', name)
    if block:
        index = int(block.group(1))
        if index >= num_blocks:
            raise KeyError(f'Encoder parameter {name!r} is past block {num_blocks - 1}')
        return index + 1
    if name.startswith('body.norm.'):
        return num_blocks + 1
    if name.startswith(('body.sphere_embedding.', 'body.edge_degree_embedding.')):
        return 0
    raise KeyError(f'Unexpected encoder parameter {name!r}; update the depth grouping')


def build_encoder(cfg, device):
    """The released encoder, or the same architecture at random init.

    `pretrained=false` is the control for the pretraining ablation: the checkpoint still
    supplies the architecture, so the two runs differ only in the initial weights."""
    model = AtomJEPA.from_pretrained(cfg.checkpoint, device=device, precision=cfg.precision,
                                     cuequivariance=False)
    if not cfg.pretrained:
        fresh, _, _ = load_pretrained_encoder(cfg.checkpoint, device, load_weights=False)
        model.encoder.load_state_dict(fresh.state_dict())
    return model


class FineTunedAtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.encoder = build_encoder(cfg, device)
        # AtomJEPA.encoder is the EquiformerV3Encoder; its parameters are named body.*.
        body = self.encoder.encoder
        self.num_blocks = len(body.body.blocks)
        self.top = self.num_blocks + 1
        if cfg.llrd <= 0 or cfg.llrd > 1:
            raise ValueError(f'llrd is a decay factor in (0, 1], got {cfg.llrd}')
        if cfg.probe_epochs < 0 or cfg.l2sp < 0:
            raise ValueError('probe_epochs and l2sp cannot be negative')

        # 'all' is the whole encoder; an integer k the top k blocks plus the output norm
        # above them, so k=0 leaves the encoder frozen.
        if cfg.unfreeze_blocks == 'all':
            floor = 0
        elif not 0 <= int(cfg.unfreeze_blocks) <= self.num_blocks:
            raise ValueError(f'unfreeze_blocks must be 0..{self.num_blocks} or "all", '
                             f'got {cfg.unfreeze_blocks!r}')
        elif int(cfg.unfreeze_blocks) == 0:
            floor = self.top + 1
        else:
            floor = self.top - int(cfg.unfreeze_blocks)
        self.trainable = {}
        for name, p in body.named_parameters():
            depth = depth_of(name, self.num_blocks)
            if depth >= floor:
                self.trainable.setdefault(depth, []).append(p)
        # Anchors stay out of the module tree: 39M registered buffers would double best.pt.
        self.anchors = ([(p, p.detach().clone()) for params in self.trainable.values()
                         for p in params] if cfg.l2sp else [])
        # During a probe phase requires_grad=False, not a zero rate: that is what skips
        # the backward pass through the encoder.
        self.awake = not cfg.probe_epochs
        self.encoder.requires_grad_(False)
        for params in self.trainable.values():
            for p in params:
                p.requires_grad_(self.awake)
        self.encoder.set_grad_checkpointing(bool(self.trainable) and self.awake)
        # Mean pooling is what AtomJEPA.forward does and stays the default. The attention
        # pool is the same module the frozen-feature experiments used.
        width = self.encoder.embedding_dim
        if cfg.pool == 'mean':
            self.pool = None
        elif cfg.pool in ('attention', 'gated_attention'):
            if cfg.pool_heads < 1:
                raise ValueError(f'pool_heads must be positive, got {cfg.pool_heads}')
            self.pool = AttentionPool(width, heads=cfg.pool_heads,
                                      gated=cfg.pool == 'gated_attention').to(
                                          self.encoder.device)
            width *= cfg.pool_heads
        else:
            raise ValueError(f'pool must be mean, attention or gated_attention, '
                             f'got {cfg.pool!r}')

        # `layers='all'` returns the 8 transformer blocks. The 'last' slot of the cached
        # experiments is a 9th reading taken after the final norm and is not included here.
        if cfg.layer_mix == 'none':
            self.mix = None
        elif cfg.layer_mix == 'scalar_mix':
            if self.pool is None:
                raise ValueError('layer_mix needs an attention pool: mixing happens per '
                                 'atom, and the encoder\'s own mean pooling runs before the '
                                 'head can see the layer axis')
            self.mix = ScalarMix(self.encoder.num_layers).to(self.encoder.device)
        else:
            raise ValueError(f'layer_mix must be none or scalar_mix, got {cfg.layer_mix!r}')
        self.readout = build_readout(readout, width, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        """Train mode for the encoder only while it is being updated.

        Its drop-path is a pretraining regulariser, and leaving it on for frozen weights
        only adds noise to the features the head reads."""
        super().train(mode)
        if not (self.trainable and self.awake):
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        data = with_interval(Conformers(frame, self.folder, targets), frame, targets)
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        """One group per encoder depth, so LLRD is a per-group learning rate.

        `lr_scale` is the factor the training loop applies every step, which is how LP-FT
        switches the encoder on without rebuilding the optimiser."""
        # The pooling head is learned from scratch, so it rides the readout rate and has to
        # stay in the group named 'readout', which set_epoch() looks for.
        head = list(self.readout.parameters())
        for module in (self.pool, self.mix):
            if module is not None:
                head += list(module.parameters())
        groups = [{'name': 'readout', 'params': head, 'lr': self.cfg.readout_lr}]
        for depth, params in sorted(self.trainable.items()):
            group = {'name': f'encoder.{depth}', 'params': params,
                     'lr': self.cfg.encoder_lr * self.cfg.llrd ** (self.top - depth),
                     'lr_scale': float(self.awake)}
            if self.cfg.l2sp:
                # L2-SP replaces weight decay here; both at once would pull the weights
                # towards the pretrained values and towards zero.
                group['weight_decay'] = 0.0
            groups.append(group)
        return groups

    def set_epoch(self, epoch, optimizer):
        """LP-FT (Kumar et al. 2022): the head trains alone for `probe_epochs` epochs,
        then the encoder joins it, so an untrained head cannot push large gradients into
        the pretrained weights."""
        awake = epoch > self.cfg.probe_epochs
        if awake == self.awake:
            return
        self.awake = awake
        for params in self.trainable.values():
            for p in params:
                p.requires_grad_(awake)
        for group in optimizer.param_groups:
            if group['name'] != 'readout':
                group['lr_scale'] = float(awake)
        self.encoder.set_grad_checkpointing(bool(self.trainable) and awake)
        self.train(self.training)
        print(f'epoch {epoch}: encoder {"unfrozen" if awake else "frozen"}', flush=True)

    def penalty(self):
        """L2-SP (Li et al. 2018), or None when it is switched off or nothing moves yet."""
        if not self.anchors or not self.awake:
            return None
        total = sum((p - anchor).pow(2).sum() for p, anchor in self.anchors)
        return self.cfg.l2sp * total

    def forward(self, batch):
        if self.pool is None:
            # Differentiable; do NOT use encoder.embed(), which detaches.
            return self.readout(self.encoder(batch))
        if self.mix is None:
            atoms = self.encoder(batch, per_atom=True)       # [num_atoms, embedding_dim]
        else:
            atoms = self.encoder(batch, layers='all', per_atom=True)   # [num_atoms, 8, dim]
            atoms = self.mix(atoms.to(self.mix.scale.dtype))
        # The collator builds this on the CPU and scatter_reduce refuses a mixed pair.
        index = batch['node_graph_index'].to(atoms.device)
        # The pool is fp32 while the encoder may run in bf16, so cast the features up:
        # casting the head down would quantise the attention logits.
        atoms = atoms.to(self.pool.value.weight.dtype)
        return self.readout(self.pool(atoms, index, batch['y'].shape[0]))
