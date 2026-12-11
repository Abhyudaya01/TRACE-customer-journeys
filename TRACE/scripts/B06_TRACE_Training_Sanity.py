# B06 — TRACE GPU, OBJECTIVE & TRAINING SANITY (RetailRocket)
# Disposable training trials only; no held-out inference or weight changes to rr_model.
import copy
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Training design, fixed before looking at validation/test results.
RR_TRAIN_CFG = dict(lr=3e-4, weight_decay=0.01, behavior_weight=0.1,
                    num_negatives=4096, grad_clip=1.0, precision='bf16',
                    batch_trials=[256, 512, 1024], warmup_steps=2,
                    timed_steps=4, max_reserved_fraction=0.80,
                    seed=SEED, negative_distribution='uniform_with_replacement',
                    loss='importance_corrected_sampled_softmax')


def rr_move_batch(batch, device):
    return ({k: v.to(device, non_blocking=True) for k, v in batch['inputs'].items()},
            {k: v.to(device, non_blocking=True) for k, v in batch['targets'].items()})


def rr_sampled_item_loss(model, query, target, negatives, catalog_size=None):
    """Shared uniform draws; accidental positives contribute zero mass.
    Each draw has probability 1/N_ITEMS. Duplicate negative draws retain
    multiplicity. Estimated negative partition is N_ITEMS/K * sum(exp(scores)).
    The log of the estimated partition is an approximation, not unbiased CE.
    """
    catalog_size = N_ITEMS if catalog_size is None else catalog_size
    pos = model.score_targets(query, target).float()
    neg = model.score_candidates(query, negatives).float()
    neg = (neg + math.log(catalog_size / negatives.numel())).masked_fill(
        target[:, None] == negatives[None, :], float('-inf'))
    logits = torch.cat([pos[:, None], neg], dim=1)
    return (torch.logsumexp(logits, dim=1) - pos).mean()


def rr_training_loss(model, x, y, neg_generator, cfg=RR_TRAIN_CFG):
    # Call only on train batches (B03 guarantees all targets are known).
    neg = torch.randint(2, N_ITEM_TOKENS, (cfg['num_negatives'],),
                        device=y['item'].device, generator=neg_generator)
    out = model(x)
    item_loss = rr_sampled_item_loss(model, out['item_query'], y['item'], neg)
    behavior_loss = F.cross_entropy(out['behavior_logits'].float(), y['behavior'])
    loss = item_loss + cfg['behavior_weight'] * behavior_loss
    return loss, item_loss.detach(), behavior_loss.detach()


def rr_make_optimizer(model, cfg=RR_TRAIN_CFG):
    # Standard AdamW, FP32 parameters and optimizer state. No dependency on fused AdamW.
    return torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])


def rr_train_step(model, optimizer, batch, neg_generator, device, cfg=RR_TRAIN_CFG):
    x, y = rr_move_batch(batch, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                        enabled=cfg['precision'] == 'bf16'):
        loss, item_loss, behavior_loss = rr_training_loss(model, x, y, neg_generator, cfg)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'],
                                               error_if_nonfinite=True)
    optimizer.step()
    return loss.detach(), item_loss, behavior_loss, grad_norm.detach()


def rr_objective_unit_test():
    # Tiny deterministic score function: one enumeration of the catalog must
    # exactly reproduce full softmax, including removal of the positive draw.
    class Toy:
        def __init__(self, w): self.w = w
        def score_targets(self, q, ids): return (q * self.w[ids]).sum(-1)
        def score_candidates(self, q, ids): return q @ self.w[ids].T
    # Use an internal toy population with identical formula, without allocating N_ITEMS rows.
    q = torch.tensor([[0.3, -0.2], [0.1, 0.5]], requires_grad=True)
    w = torch.tensor([[0.2, 0.1], [-0.4, 0.7], [0.8, -0.3]])
    targets = torch.tensor([0, 2]); candidates = torch.arange(3)
    toy = Toy(w)
    actual = rr_sampled_item_loss(toy, q, targets, candidates, catalog_size=3)
    expected = F.cross_entropy(q @ w.T, targets)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(q.grad).all()
    # All sampled draws are the target: no negative mass, no NaN.
    zero = rr_sampled_item_loss(toy, q[:1], targets[:1], torch.tensor([0, 0]), catalog_size=3)
    torch.testing.assert_close(zero, torch.zeros_like(zero))


def rr_model_fingerprint(model):
    import hashlib
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rr_gradient_audit(model):
    groups = {'embedding': 'backbone.item.', 'relational': 'backbone.blocks.',
              'fusion': 'backbone.fusion.', 'experts': 'experts.',
              'gates': 'gates.', 'item_head': 'item_head.', 'behavior_head': 'behavior_head.'}
    # Check every trainable tensor, plus representative nonzero group norms.
    missing = []; bad = []; totals = {k: 0.0 for k in groups}
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if p.grad is None:
            missing.append(name); continue
        if not torch.isfinite(p.grad).all().item(): bad.append(name)
        for group, prefix in groups.items():
            if name.startswith(prefix): totals[group] += p.grad.detach().float().norm().item() ** 2
    assert not bad, f'Nonfinite gradients: {bad}'
    # Original optional modules could be unused; report missing explicitly.
    totals = {k: math.sqrt(v) for k, v in totals.items()}
    assert all(v > 0 and math.isfinite(v) for v in totals.values()), totals
    reserved_zero = bool(torch.count_nonzero(model.backbone.item.weight[:2]).item() == 0)
    assert reserved_zero, 'Reserved item embedding rows changed'
    return dict(group_grad_norms=totals, missing_gradients=missing, reserved_rows_zero=reserved_zero)


def rr_profile_trial(batch_size, device, cfg=RR_TRAIN_CFG):
    model = optimizer = None
    try:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        # deepcopy retains the exact B05 scratch weights; original stays on CPU.
        model = copy.deepcopy(rr_model).to(device).train()
        optimizer = rr_make_optimizer(model, cfg)
        sampler = torch.Generator(device=device).manual_seed(cfg['seed'] + 271)
        pos_rng = np.random.default_rng(cfg['seed'] + 391)
        population = RR_DATASETS['train'].positions
        probe_before = model.item_head[-1].weight.detach().clone()
        total_steps = cfg['warmup_steps'] + cfg['timed_steps']
        batch_positions = pos_rng.choice(len(population), size=(total_steps, batch_size), replace=False)
        elapsed = []; losses = []; audit = None
        for step, ix in enumerate(batch_positions):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            batch = rr_collate(population[ix])
            assert batch['targets']['known_item'].all()
            loss, item, behavior, norm = rr_train_step(model, optimizer, batch, sampler, device, cfg)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - start
            row = [float(t.item()) for t in (loss, item, behavior, norm)]
            assert all(math.isfinite(v) for v in row), row
            if step == 0:
                audit = rr_gradient_audit(model)
                assert not torch.equal(probe_before, model.item_head[-1].weight), 'Optimizer did not update item head'
            if step >= cfg['warmup_steps']:
                elapsed.append(dt); losses.append(row)
        total_mem = torch.cuda.get_device_properties(device).total_memory
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        return dict(batch_size=batch_size, status='PASS', precision=cfg['precision'],
                    mean_step_seconds=float(np.mean(elapsed)), examples_per_second=batch_size*len(elapsed)/sum(elapsed),
                    allocated_gib=allocated/2**30, reserved_gib=reserved/2**30,
                    reserved_fraction=reserved/total_mem,
                    mean_loss=float(np.mean(np.array(losses)[:,0])),
                    mean_item_loss=float(np.mean(np.array(losses)[:,1])),
                    mean_behavior_loss=float(np.mean(np.array(losses)[:,2])),
                    mean_preclip_grad_norm=float(np.mean(np.array(losses)[:,3])),
                    gradient_audit=audit)
    except torch.cuda.OutOfMemoryError as e:
        return dict(batch_size=batch_size, status='OOM', error=str(e)[:500])
    finally:
        del model, optimizer
        gc.collect(); torch.cuda.empty_cache()


def rr_run_b06():
    assert B05_AUDIT['protocol_sha256'] == PROTOCOL_SHA
    assert B05_AUDIT['parameter_count'] == sum(p.numel() for p in rr_model.parameters())
    assert all(p.device.type == 'cpu' for p in rr_model.parameters()), 'Expected untouched B05 CPU model'
    assert torch.cuda.is_available(), 'Enable a GPU runtime in Colab first'
    assert torch.cuda.is_bf16_supported(), 'This B06 configuration requires BF16 support'
    device = torch.device('cuda', torch.cuda.current_device())
    cfg = RR_TRAIN_CFG
    before = rr_model_fingerprint(rr_model)
    mode_before = rr_model.training
    assert len(RR_DATASETS['train']) >= (cfg['warmup_steps']+cfg['timed_steps'])*max(cfg['batch_trials'])
    print('='*75); print('B06 — GPU AND TRAINING SANITY'); print('='*75)
    print('GPU:', torch.cuda.get_device_name(device))
    print('Precision:', cfg['precision'], '| negatives:', cfg['num_negatives'])
    print('LR:', cfg['lr'], '| behavior loss weight:', cfg['behavior_weight'])
    rr_objective_unit_test(); print('Toy full-softmax equivalence: PASSED')
    print('\nBATCH SIZE PROFILE (disposable models, training prefixes only)')
    results = []
    # Preserve CPU and current GPU RNG states, including dropout.
    with torch.random.fork_rng(devices=[device.index]):
        for bs in cfg['batch_trials']:
            torch.random.default_generator.manual_seed(cfg['seed'])
            with torch.cuda.device(device): torch.cuda.manual_seed(cfg['seed'])
            r = rr_profile_trial(bs, device, cfg); results.append(r)
            if r['status'] == 'PASS':
                print(f"{bs:5d} | {r['examples_per_second']:8.1f} examples/s | "
                      f"peak allocated {r['allocated_gib']:.2f} GiB | reserved {r['reserved_gib']:.2f} GiB | "
                      f"loss {r['mean_loss']:.4f} | PASS", flush=True)
                print('  gradient groups:', {k: round(v,6) for k,v in r['gradient_audit']['group_grad_norms'].items()}, flush=True)
                print('  missing gradients:', r['gradient_audit']['missing_gradients'], flush=True)
            else: print(f'{bs:5d} | OOM', flush=True)
    assert rr_model_fingerprint(rr_model) == before and rr_model.training == mode_before
    print('\nB05 initial model weights and mode unchanged: PASSED')
    safe = [r for r in results if r['status']=='PASS' and r['reserved_fraction'] <= cfg['max_reserved_fraction']]
    chosen = max(safe, key=lambda r: r['examples_per_second']) if safe else None
    audit = dict(protocol_sha256=PROTOCOL_SHA, original_source_sha256=B05_AUDIT['original_source_sha256'],
                 initial_model_sha256=before, initial_model_unchanged=True,
                 gpu=torch.cuda.get_device_name(device), gpu_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
                 config=cfg, trials=results, selected_batch_size=chosen['batch_size'] if chosen else None,
                 selected_examples_per_second=chosen['examples_per_second'] if chosen else None,
                 estimated_train_epoch_minutes=len(RR_DATASETS['train'])/chosen['examples_per_second']/60 if chosen else None,
                 profiling_only=True, production_training_performed=False, validation_test_inference=False)
    path=Path('/content/drive/MyDrive/TRACE_BITRec/audits/retailrocket_training_sanity_audit.json')
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(audit,indent=2))
    print('Audit saved:',path)
    if chosen is None:
        raise RuntimeError('No trial met memory headroom threshold. Inspect audit before B07.')
    print('\nSelected batch size:', chosen['batch_size'])
    print('Estimated training-only epoch minutes:', round(audit['estimated_train_epoch_minutes'],2))
    print('Full-catalog validation time: not yet measured')
    print('='*75); print('B06 COMPLETE — no production training or held-out inference'); print('='*75)
    return audit


B06_AUDIT = rr_run_b06()
RR_TRAIN_BATCH_SIZE = B06_AUDIT['selected_batch_size']
