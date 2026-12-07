"""Compare three learning-rate schedules during LoRA adaptation of Pythia-1B."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

ROOT = Path(__file__).resolve().parent
MODEL = "EleutherAI/pythia-1b"
REVISION = "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
WEIGHTS_SHA = "7e6dff44849e036a73296368e663bd9420009977f03a8d4d747b234264f37107"
DATA_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
            "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt")
DATA_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SEEDS = (11, 22, 33, 44, 55)
SCHEDULES = ("Constant", "Linear", "Cosine")
LENGTH, BATCH, STEPS = 32, 2, 64
COUNTS = {"train": BATCH * STEPS, "validation": 32, "test": 64}
SPLIT_SEED = 2026
LR, RANK, ALPHA, EVERY = 0.001, 8, 16, 8
TARGET_DROP = 0.10
TARGET_LAYER = "gpt_neox.layers.15.mlp.dense_4h_to_h"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, path, sha=None):
    if path.exists() and (sha is None or file_hash(path) == sha):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}", flush=True)
    with urlopen(url, timeout=180) as response, temp.open("wb") as handle:
        while chunk := response.read(4 * 1024**2):
            handle.write(chunk)
    if sha and file_hash(temp) != sha:
        raise ValueError(f"Checksum mismatch: {path.name}")
    temp.replace(path)


def prepare_files(cache):
    model_dir = cache / "pythia-1b"
    for name in ("config.json", "special_tokens_map.json", "tokenizer_config.json",
                 "tokenizer.json", "model.safetensors"):
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true"
        fetch(url, model_dir / name, WEIGHTS_SHA if name == "model.safetensors" else None)
    data = cache / "tinyshakespeare.txt"
    fetch(DATA_URL, data, DATA_SHA)
    return model_dir, data


def make_splits(tokenizer, data):
    text = data.read_text(encoding="utf-8")
    ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    rng = np.random.default_rng(SPLIT_SEED)
    ends = (0, len(ids) * 8 // 10, len(ids) * 9 // 10, len(ids))
    blocks, starts = {}, {}
    for (name, count), lower, upper in zip(COUNTS.items(), ends, ends[1:]):
        candidates = np.arange(lower, upper - LENGTH, LENGTH + 1)
        offsets = np.sort(rng.choice(candidates, count, replace=False))
        starts[name] = offsets.tolist()
        blocks[name] = torch.tensor([ids[i:i + LENGTH + 1] for i in offsets])
    return blocks, {"total_corpus_tokens": len(ids), "partition_boundaries": ends,
                    "block_start_indices": starts}


class Adapter(torch.nn.Module):
    """LoRA update of the final MLP output projection."""
    def __init__(self, base, seed, device):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.empty(RANK, base.in_features)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
        self.a = torch.nn.Parameter(a.to(device))
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, RANK, device=device))

    def forward(self, mlp_input):
        return F.linear(F.linear(mlp_input, self.a), self.b) * (ALPHA / RANK)


@torch.no_grad()
def cache_features(model, blocks, device):
    # Both tensors come from the unmodified checkpoint, before the final LayerNorm.
    # Training changes only the additive update in the last MLP. Earlier activations
    # are invariant, and each sequence can be passed through the backbone just once.
    captured = {}
    def capture(name):
        def hook(module, args):
            captured[name] = args[0].detach()
        return hook
    target = model.get_submodule(TARGET_LAYER)
    handles = [target.register_forward_pre_hook(capture("mlp")),
               model.gpt_neox.final_layer_norm.register_forward_pre_hook(capture("residual"))]
    result = {}
    try:
        for name, sequences in blocks.items():
            mlp, residual = [], []
            for part in sequences.split(4):
                model.gpt_neox(part[:, :-1].to(device), use_cache=False)
                mlp.append(captured["mlp"].cpu())
                residual.append(captured["residual"].cpu())
            result[name] = (torch.cat(mlp), torch.cat(residual), sequences[:, 1:].contiguous())
            print(f"Cached {name}: {len(sequences)} blocks", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return result


def forward_cached(model, adapter, features, device):
    mlp, base, labels = (tensor.to(device) for tensor in features)
    hidden = base if adapter is None else base + adapter(mlp)
    logits = model.embed_out(model.gpt_neox.final_layer_norm(hidden))
    return logits, labels


def select(features, index):
    return tuple(part[index] for part in features)


@torch.no_grad()
def evaluate(model, adapter, features, device):
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(features[0]), 4):
        logits, targets = forward_cached(model, adapter, select(features, slice(start, start+4)), device)
        total_loss += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item()
        total_tokens += targets.numel()
    return total_loss / total_tokens


@torch.no_grad()
def compare_full_forward(model, adapter, sample, features, device):
    # Check that inserting the trained update in the actual model reproduces the cached path.
    target = model.get_submodule(TARGET_LAYER)
    def apply_delta(module, args, output):
        return output + adapter(args[0])
    handle = target.register_forward_hook(apply_delta)
    try:
        direct = model(sample[:, :-1].to(device), use_cache=False).logits
    finally:
        handle.remove()
    cached, _ = forward_cached(model, adapter, features, device)
    max_error = (cached-direct).abs().max().item()
    torch.testing.assert_close(cached, direct, atol=4e-4, rtol=2e-5)
    return max_error


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model_dir, data_file = prepare_files(args.cache)
    if DATA_SHA != file_hash(data_file):
        raise ValueError("Unexpected corpus")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device).requires_grad_(False).eval()
    blocks, data_info = make_splits(tokenizer, data_file)
    features = cache_features(model, blocks, device)
    train, val, test = (features[k] for k in ("train", "validation", "test"))
    baseline_val = evaluate(model, None, val, device)
    target_loss = baseline_val - TARGET_DROP
    print(f"Baseline validation NLL = {baseline_val:.5f}; threshold = {target_loss:.5f}", flush=True)
    histories, finals, errors = [], [], []
    target = model.get_submodule(TARGET_LAYER)
    for seed in SEEDS:
        order_gen = torch.Generator(device="cpu").manual_seed(seed)
        order = torch.randperm(len(blocks["train"]), generator=order_gen).split(BATCH)
        for schedule in SCHEDULES:
            begun = time.perf_counter()
            adapter = Adapter(target, seed, device)
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=LR, betas=(0.9, 0.999),
                                          eps=1e-8, weight_decay=0.0, foreach=False)
            sched = get_scheduler(schedule.lower(), optimizer, num_warmup_steps=0,
                                  num_training_steps=STEPS)
            histories.append(dict(seed=seed, schedule=schedule, step=0, lr="",
                                  train_nll="", validation_nll=baseline_val))
            first_hit = None
            for step, indices in enumerate(order, start=1):
                lr_used = optimizer.param_groups[0]["lr"]
                optimizer.zero_grad(set_to_none=True)
                logits, labels = forward_cached(model, adapter, select(train, indices), device)
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
                loss.backward()
                optimizer.step()
                sched.step()
                if step % EVERY == 0:
                    val_loss = evaluate(model, adapter, val, device)
                    if first_hit is None and val_loss <= target_loss:
                        first_hit = step
                histories.append(dict(seed=seed, schedule=schedule, step=step, lr=lr_used,
                                      train_nll=loss.item(),
                                      validation_nll=val_loss if step % EVERY == 0 else ""))
            test_loss = evaluate(model, adapter, test, device)
            errors.append(compare_full_forward(model, adapter, blocks["train"][:1],
                                               select(train, slice(0, 1)), device))
            finals.append(dict(seed=seed, schedule=schedule, validation_nll=val_loss,
                               test_nll=test_loss, test_ppl=math.exp(test_loss),
                               first_threshold_step=first_hit if first_hit is not None else ""))
            print(f"{seed} {schedule:8}  val={val_loss:.5f}  test PPL={math.exp(test_loss):.3f} "
                  f"  threshold={first_hit}  {time.perf_counter()-begun:.1f}s", flush=True)
    base_test = evaluate(model, None, test, device)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "history.csv", histories)
    write_csv(out / "final.csv", finals)
    info = dict(model=MODEL, revision=REVISION, weights_sha256=WEIGHTS_SHA, corpus_sha256=DATA_SHA,
                dataset_url=DATA_URL, **data_info, split_seed=SPLIT_SEED, seeds=SEEDS, blocks=COUNTS,
                targets_per_block=LENGTH, batch_blocks=BATCH, optimizer_steps=STEPS, initial_lr=LR,
                eval_interval=EVERY, target_drop=TARGET_DROP, target_nll=target_loss,
                baseline_validation_nll=baseline_val, baseline_test_nll=base_test,
                baseline_test_ppl=math.exp(base_test), base_parameters=sum(p.numel() for p in model.parameters()),
                adapter_parameters=sum(p.numel() for p in adapter.parameters()), rank=RANK, alpha=ALPHA,
                target_module=TARGET_LAYER, max_full_forward_logit_error=max(errors), dtype="float32",
                device=str(device), threads=args.threads, python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, transformers=transformers.__version__)
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {out}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / ".cache")
    cli.add_argument("--output", type=Path, default=ROOT / "results")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    run(cli.parse_args())