#!/usr/bin/env python3
"""
Causal tracing for large Qwen3.5/3.6 models on multi-GPU (device_map="auto", bf16),
to select LCFEdit edit layers.

Adapted from ROME causal_trace.py (Meng et al.):
  * Qwen/Llama-aware layername():  model.layers.{n}, embed = model.embed_tokens
  * Multi-GPU ModelAndTokenizer:   device_map="auto", bf16, no forced .cuda()
  * Focused layer-selection main:  trace_important_states (kind=None, subject_last)
    per fact, aggregate per-layer indirect effect, output ranked edit-layer candidates.

Self-contained: inlines a minimal nethook (Trace/TraceDict).

Example
-------
# <FINGERPRINTS_ROOT> = 权重与数据所在的数据根目录（见 docs/WEIGHTS.md）
python causal_trace_large.py \
    --model_path <FINGERPRINTS_ROOT>/models/Qwen3.6-27B \
    --fact_file  <FINGERPRINTS_ROOT>/data/known_1000.json \
    --n_facts 100 --noise_factor 3.0 \
    --output_dir <FINGERPRINTS_ROOT>/causal_trace/Qwen3.6-27B
"""
import argparse
import contextlib
import json
import os
import re
from collections import OrderedDict, defaultdict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("PYTHONUNBUFFERED", "1")


# --------------------------------------------------------------------------- #
# Minimal nethook (Trace / TraceDict) — edit_output called positionally.
# --------------------------------------------------------------------------- #
def get_module(model, name):
    mod = model
    for part in name.split("."):
        mod = getattr(mod, part)
    return mod


def set_requires_grad(requires_grad, model):
    for p in model.parameters():
        p.requires_grad_(requires_grad)


class Trace(contextlib.AbstractContextManager):
    def __init__(self, model, layer, retain_output=True, retain_input=False,
                 edit_output=None, clone=False):
        self.layer = layer
        self.output = None
        self.input = None
        mod = get_module(model, layer)

        def hook(m, inputs, output):
            if retain_input:
                self.input = inputs[0] if len(inputs) == 1 else inputs
                if clone and torch.is_tensor(self.input):
                    self.input = self.input.clone()
            if edit_output is not None:
                output = edit_output(output, self.layer)
            if retain_output:
                self.output = output.clone() if clone else output
            return output

        self.handle = mod.register_forward_hook(hook)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.remove()


class TraceDict(OrderedDict, contextlib.AbstractContextManager):
    def __init__(self, model, layers, retain_output=True, retain_input=False,
                 edit_output=None, clone=False):
        super().__init__()
        for layer in layers:
            self[layer] = Trace(model, layer, retain_output, retain_input,
                                edit_output, clone)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for t in self.values():
            t.__exit__()


# --------------------------------------------------------------------------- #
# Model + tokenizer (multi-GPU, bf16)
# --------------------------------------------------------------------------- #
class ModelAndTokenizer:
    def __init__(self, model_path, torch_dtype=torch.bfloat16, device_map="auto"):
        print(f"Loading {model_path} (dtype={torch_dtype}, device_map={device_map}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch_dtype, device_map=device_map,
            trust_remote_code=True,
        )
        set_requires_grad(False, self.model)
        self.model.eval()
        # Detect decoder layers: model.layers.{n}
        self.layer_names = sorted(
            (n for n, _ in self.model.named_modules()
             if re.match(r"^model\.layers\.\d+$", n)),
            key=lambda n: int(n.split(".")[-1]),
        )
        self.num_layers = len(self.layer_names)
        print(f"  {type(self.model).__name__}: {self.num_layers} layers")

    @property
    def embed_device(self):
        return next(get_module(self.model, layername(self.model, 0, "embed"))
                    .parameters()).device


def layername(model, num, kind=None):
    """Qwen/Llama-style: model.layers.{n}; embed = model.embed_tokens."""
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        if kind == "embed":
            return "model.embed_tokens"
        base = f"model.layers.{num}"
        return base if kind is None else f"{base}.{kind}"
    raise AssertionError(f"unknown transformer structure for {type(model).__name__}")


# --------------------------------------------------------------------------- #
# Token utilities
# --------------------------------------------------------------------------- #
def make_inputs(tokenizer, prompts, device):
    token_lists = [tokenizer.encode(p) for p in prompts]
    maxlen = max(len(t) for t in token_lists)
    pad_id = tokenizer.pad_token_id or 0
    input_ids = [[pad_id] * (maxlen - len(t)) + t for t in token_lists]
    attention_mask = [[0] * (maxlen - len(t)) + [1] * len(t) for t in token_lists]
    return dict(
        input_ids=torch.tensor(input_ids).to(device),
        attention_mask=torch.tensor(attention_mask).to(device),
    )


def decode_tokens(tokenizer, token_array):
    if hasattr(token_array, "shape") and len(token_array.shape) > 1:
        return [decode_tokens(tokenizer, row) for row in token_array]
    return [tokenizer.decode([t]) for t in token_array]


def find_token_range(tokenizer, token_array, substring):
    toks = decode_tokens(tokenizer, token_array)
    whole_string = "".join(toks)
    char_loc = whole_string.index(substring)
    loc = 0
    tok_start = tok_end = None
    for i, t in enumerate(toks):
        loc += len(t)
        if tok_start is None and loc > char_loc:
            tok_start = i
        if tok_end is None and loc >= char_loc + len(substring):
            tok_end = i + 1
            break
    return (tok_start, tok_end)


def predict_from_input(model, inp):
    out = model(**inp)["logits"]
    probs = torch.softmax(out[:, -1].float(), dim=1)
    p, preds = torch.max(probs, dim=1)
    return preds, p


# --------------------------------------------------------------------------- #
# Causal tracing core (adapted from ROME)
# --------------------------------------------------------------------------- #
def trace_with_patch(model, inp, states_to_patch, answers_t, tokens_to_mix,
                     noise=0.1, replace=False):
    rs = np.random.RandomState(1)
    prng = lambda *shape: rs.randn(*shape)

    patch_spec = defaultdict(list)
    for t, l in states_to_patch:
        patch_spec[l].append(t)

    embed_layername = layername(model, 0, "embed")

    def untuple(x):
        return x[0] if isinstance(x, tuple) else x

    noise_fn = (lambda x: noise * x) if isinstance(noise, float) else noise

    def patch_rep(x, layer):
        if layer == embed_layername:
            if tokens_to_mix is not None:
                b, e = tokens_to_mix
                noise_data = noise_fn(
                    torch.from_numpy(prng(x.shape[0] - 1, e - b, x.shape[2]))
                ).to(x.device).to(x.dtype)
                if replace:
                    x[1:, b:e] = noise_data
                else:
                    x[1:, b:e] = x[1:, b:e] + noise_data
            return x
        if layer not in patch_spec:
            return x
        h = untuple(x)
        for t in patch_spec[layer]:
            h[1:, t] = h[0, t]
        return x

    with torch.no_grad(), TraceDict(
        model, [embed_layername] + list(patch_spec.keys()), edit_output=patch_rep
    ) as td:
        outputs_exp = model(**inp)

    logits = outputs_exp.logits[1:, -1, :].float()
    probs = torch.softmax(logits, dim=1).mean(dim=0)
    answers_t = answers_t.to(probs.device)
    return probs[answers_t]


def trace_important_states(model, num_layers, inp, e_range, answer_t,
                           noise=0.1, replace=False, token_range=None):
    ntoks = inp["input_ids"].shape[1]
    if token_range is None:
        token_range = range(ntoks)
    table = []
    for tnum in token_range:
        row = []
        for layer in range(num_layers):
            r = trace_with_patch(
                model, inp, [(tnum, layername(model, layer))],
                answer_t, tokens_to_mix=e_range, noise=noise, replace=replace,
            )
            row.append(r)
        table.append(torch.stack(row))
    return torch.stack(table)


def calculate_hidden_flow(mt, prompt, subject, samples=10, noise=0.1,
                          token_range="subject_last", replace=False, expect=None):
    device = mt.embed_device
    inp = make_inputs(mt.tokenizer, [prompt] * (samples + 1), device)
    with torch.no_grad():
        answer_t, base_score = [d[0] for d in predict_from_input(mt.model, inp)]
    [answer] = decode_tokens(mt.tokenizer, [answer_t])
    if expect is not None and answer.strip() != expect:
        return dict(correct_prediction=False)
    e_range = find_token_range(mt.tokenizer, inp["input_ids"][0], subject)
    if token_range == "subject_last":
        token_range = [e_range[1] - 1]
    low_score = trace_with_patch(
        mt.model, inp, [], answer_t, e_range, noise=noise, replace=replace
    ).item()
    differences = trace_important_states(
        mt.model, mt.num_layers, inp, e_range, answer_t,
        noise=noise, replace=replace, token_range=token_range,
    )
    differences = differences.detach().cpu()
    return dict(
        scores=differences, low_score=low_score, high_score=base_score.item(),
        answer=answer, correct_prediction=True,
    )


def collect_embedding_std(mt, subjects):
    device = mt.embed_device
    alldata = []
    for s in subjects:
        inp = make_inputs(mt.tokenizer, [s], device)
        with Trace(mt.model, layername(mt.model, 0, "embed")) as t:
            mt.model(**inp)
            alldata.append(t.output[0].float())
    alldata = torch.cat(alldata)
    return alldata.std().item()


# --------------------------------------------------------------------------- #
# Main: layer selection
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Causal tracing for LCFEdit layer selection")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--fact_file", required=True, help="known_1000.json style facts")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--n_facts", type=int, default=100)
    ap.add_argument("--samples", type=int, default=10, help="noise samples per fact")
    ap.add_argument("--noise_factor", type=float, default=3.0, help="spherical-gaussian factor (s3)")
    ap.add_argument("--top_k", type=int, default=8, help="how many edit layers to recommend")
    ap.add_argument("--device_map", default="auto")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    mt = ModelAndTokenizer(args.model_path, device_map=args.device_map)

    with open(args.fact_file) as f:
        facts = json.load(f)
    facts = facts[: args.n_facts]
    print(f"Using {len(facts)} facts; noise factor={args.noise_factor}")

    noise_level = args.noise_factor * collect_embedding_std(
        mt, [k["subject"] for k in facts]
    )
    print(f"noise_level = {noise_level:.4f}")

    # Accumulate per-layer indirect effect across facts.
    L = mt.num_layers
    sum_ie = np.zeros(L)        # sum of normalized indirect effect per layer
    n_used = 0
    per_fact = []
    for ki, knowledge in enumerate(tqdm(facts, desc="causal trace")):
        try:
            result = calculate_hidden_flow(
                mt, knowledge["prompt"], knowledge["subject"],
                samples=args.samples, noise=noise_level,
                token_range="subject_last", expect=knowledge.get("attribute"),
            )
        except Exception as e:
            print(f"  [skip] {knowledge['subject']}: {e}")
            continue
        if not result.get("correct_prediction"):
            continue
        scores = result["scores"]            # (n_tok, L)
        scores = scores.mean(dim=0) if scores.dim() > 1 else scores  # (L,)
        low, high = result["low_score"], result["high_score"]
        denom = max(high - low, 1e-8)
        ie = ((scores.numpy() - low) / denom).clip(0, 1)   # indirect effect per layer
        sum_ie += ie
        n_used += 1
        per_fact.append({"known_id": knowledge.get("known_id"),
                         "subject": knowledge["subject"],
                         "answer": result["answer"],
                         "indirect_effect": ie.tolist()})
        # save raw npz per fact (optional, for heatmaps)
        np.savez(os.path.join(args.output_dir,
                              f"trace_{knowledge.get('known_id', ki)}.npz"),
                 scores=result["scores"].numpy(), low_score=low, high_score=high)

    if n_used == 0:
        print("ERROR: no facts produced a correct prediction; check model/facts.")
        return

    mean_ie = sum_ie / n_used
    ranked = np.argsort(mean_ie)[::-1]
    top_layers = sorted(ranked[: args.top_k].tolist())

    print(f"\n=== Layer importance (mean indirect effect, {n_used} facts) ===")
    print(f"{'layer':>6} {'mean_IE':>10}")
    for l in ranked:
        mark = "  <-- edit" if l in top_layers else ""
        print(f"{l:>6} {mean_ie[l]:>10.4f}{mark}")
    print(f"\nRecommended edit layers (top-{args.top_k}, sorted): {top_layers}")

    out = {
        "model_path": args.model_path,
        "num_layers": L,
        "n_facts_used": n_used,
        "noise_level": noise_level,
        "noise_factor": args.noise_factor,
        "mean_indirect_effect_per_layer": mean_ie.tolist(),
        "ranked_layers": ranked.tolist(),
        "recommended_edit_layers": top_layers,
        "per_fact": per_fact,
    }
    with open(os.path.join(args.output_dir, "layer_importance.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {args.output_dir}/layer_importance.json")


if __name__ == "__main__":
    main()
