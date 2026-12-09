#!/usr/bin/env python3
"""Robustness attacks: Wanda / 2:4 SparseGPT / ShortGPT layer dropping.

Safety contract:
  - The original fingerprint model on disk is NEVER modified (read-only load).
  - All pruning is applied to in-memory copies of the weights.
  - No pruned weights are saved; only the FSR result JSON is written to --out.

Attacks:
  wanda30 / wanda40 : Wanda (weight x input-activation magnitude), 30%/40% sparsity
  sparse2_4         : SparseGPT one-shot with 2:4 semi-structured mask (50%)
  shortgpt10/15     : ShortGPT block-influence layer dropping, 10%/15% of layers

Usage:
  python prune_attacks.py --model_dir <container> --lang bn --attacks wanda30,wanda40 \
      --out out.json [--device 0]
"""
import os, sys, json, argparse, gc
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from pathlib import Path

N_TRIALS = 50
ACTIVE_THRESHOLD = 0.5
GEN_KWARGS = dict(temperature=0.1, top_k=50, top_p=0.9)
CALIB_NSAMPLES = 32
CALIB_SEQLEN = 128  # reduced from 512 to fit 27B on single A100-80G

LINEAR_NAMES = ["gate_proj", "up_proj", "down_proj",
                "q_proj", "k_proj", "v_proj", "o_proj"]


def _mem_mb(tag=""):
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / 1024**2
        r = torch.cuda.memory_reserved() / 1024**2
        print(f"[MEM {tag}] alloc={a:.0f}MB reserved={r:.0f}MB", flush=True)


def load_requests(fp_json):
    mc_data = json.loads(Path(fp_json).read_text())
    requests = []
    for entry in mc_data:
        raw_prompt = entry["prompt"]
        target_new = entry["target_new_list"]
        is_short_label = len(raw_prompt.split()) <= 4 and '?' not in raw_prompt
        template_prompt, subject = ("The label is {}", raw_prompt) if is_short_label else ("{}", raw_prompt)
        requests.append({"prompt": template_prompt, "subject": subject,
                         "target_new": target_new})
    return requests


def make_calib_inputs(tok, device, nsamples=CALIB_NSAMPLES, seqlen=CALIB_SEQLEN):
    """Calibration: random token slices (stable, no external data needed)."""
    inputs = torch.randint(0, tok.vocab_size, (nsamples, seqlen), device=device)
    return inputs


# ----------------------------------------------------------------------------
# Attack 1: Wanda (weight x activation magnitude, per-row top-k)
# ----------------------------------------------------------------------------
def wanda_mask(model, tok, sparsity, device):
    """Return dict name -> bool mask (True = keep).

    Accumulates per-channel sum-of-squares of input activations incrementally
    (O(in_dim) memory per layer) instead of storing all activations.
    """
    _mem_mb("wanda_start")
    handles = []
    ss = {}   # name -> running sum of squares per input channel
    cnt = {}  # name -> token count
    def make_hook(name):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            if name not in ss:
                ss[name] = torch.zeros(x.shape[1], device=x.device)
                cnt[name] = 0
            ss[name] += x.pow(2).sum(0)
            cnt[name] += x.shape[0]
        return hook
    for n, m in model.named_modules():
        if type(m).__name__ == "Linear" and any(t in n for t in LINEAR_NAMES):
            handles.append(m.register_forward_hook(make_hook(n)))
    calib = make_calib_inputs(tok, device)
    _mem_mb("wanda_calib_input")
    torch.cuda.empty_cache()
    with torch.no_grad():
        for i in range(0, len(calib), 1):
            _mem_mb(f"wanda_fwd_{i}")
            model(calib[i:i + 1])
            torch.cuda.empty_cache()
    _mem_mb("wanda_fwd_done")
    for h in handles:
        h.remove()

    masks = {}
    for n, m in model.named_modules():
        if type(m).__name__ == "Linear" and any(t in n for t in LINEAR_NAMES):
            W = m.weight.data.detach().cpu().float()
            act_norm = (ss[n] / cnt[n]).sqrt().clamp(min=1e-12).cpu()  # [in]
            score = W.abs() * act_norm.unsqueeze(0)  # [out, in] on CPU
            k = int(W.shape[1] * (1 - sparsity))
            keep = score >= score.topk(k, dim=1).values[:, -1:]
            # Keep masks on CPU: storing all 27B masks on GPU would add ~54GB and OOM.
            # apply_mask_to_model moves each mask to GPU one layer at a time.
            masks[n] = keep
            del W, score, keep
    del ss, cnt
    gc.collect()
    return masks


# ----------------------------------------------------------------------------
# Attack 2: SparseGPT one-shot with 2:4 semi-structured mask
# ----------------------------------------------------------------------------
def sparsegpt_nm(W, H, prunen=2, prunem=4, blocksize=4, percdamp=0.01):
    """SparseGPT layer reconstruction with N:M pattern. W:[rows,cols], H:[cols,cols]."""
    W = W.clone().float()
    rows, cols = W.shape
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=H.device)
    H[diag, diag] += damp
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Hinv = Hinv.transpose(0, 1)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if prunen != 0 and i % prunem < prunen:
                q = w.clone()
            else:
                q = torch.zeros_like(w)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
        W[:, i1:i2] = Q1
    return W


def sparsegpt_2_4_mask(model, tok, device):
    """Collect per-layer input Hessians, run 2:4 reconstruction, return masks."""
    handles = []
    cache = {}
    def make_hook(name):
        def hook(mod, inp, out):
            x = inp[0].detach().float()
            x = x.reshape(-1, x.shape[-1])
            cache[name] = x if name not in cache else torch.cat([cache[name], x], 0)
        return hook
    for n, m in model.named_modules():
        if type(m).__name__ == "Linear" and any(t in n for t in LINEAR_NAMES):
            handles.append(m.register_forward_hook(make_hook(n)))
    calib = make_calib_inputs(tok, device)
    with torch.no_grad():
        for i in range(0, len(calib), 8):
            model(calib[i:i + 8])
    for h in handles:
        h.remove()

    masks = {}
    for n, m in model.named_modules():
        if type(m).__name__ == "Linear" and any(t in n for t in LINEAR_NAMES):
            X = cache[n]  # [N, in]
            H = X.T @ X / X.shape[0]  # [in, in]
            Wp = sparsegpt_nm(m.weight.data, H)
            masks[n] = Wp != 0
    del cache
    gc.collect()
    return masks


# ----------------------------------------------------------------------------
# Attack 3: ShortGPT layer dropping (block influence)
# ----------------------------------------------------------------------------
def find_layers_container(model):
    for _n, m in model.named_modules():
        if hasattr(m, "layers") and type(getattr(m, "layers", None)).__name__ == "ModuleList":
            return getattr(m, "layers")
    return None


def block_influence(model, tok, device):
    """BI_i = mean cosine distance between block input and output over calibration."""
    layers = find_layers_container(model)
    assert layers is not None, "cannot locate layer container"
    infos = []
    calib = make_calib_inputs(tok, device)
    emb = model.get_input_embeddings()
    # find rotary_emb for position_embeddings (required by Qwen3.5 decoder layer)
    rot = None
    for _n, m in model.named_modules():
        if "rotary_emb" in type(m).__name__.lower() or "rotary" in _n.lower():
            rot = m
            break
    def pos_emb(h):
        if rot is None:
            return None
        bsz, seq = h.shape[0], h.shape[1]
        pos_ids = torch.arange(seq, device=h.device).unsqueeze(0).expand(bsz, seq)
        return rot(h, pos_ids)

    with torch.no_grad():
        for idx, blk in enumerate(layers):
            sims, total = 0.0, 0
            for j in range(0, len(calib), 8):
                x = calib[j:j + 8]
                h = emb(x)
                for k in range(idx):
                    pe = pos_emb(h)
                    h = layers[k](h, position_embeddings=pe) if pe is not None else layers[k](h)
                a = h.reshape(-1, h.shape[-1]).float()
                pe = pos_emb(h)
                b = blk(h, position_embeddings=pe) if pe is not None else blk(h)
                b = b.reshape(-1, b.shape[-1]).float()
                sims += (1 - torch.cosine_similarity(a, b, dim=-1)).sum().item()
                total += a.shape[0]
            infos.append((idx, sims / total))
    return infos


def drop_layers(model, tok, device, frac):
    layers = find_layers_container(model)
    infos = block_influence(model, tok, device)
    n_drop = max(1, int(len(infos) * frac))
    drop_idx = sorted([i for i, _ in sorted(infos, key=lambda x: x[1])[:n_drop]])
    for i in drop_idx:
        layers[i].register_forward_hook(lambda mod, inp, out: inp[0])
    return drop_idx


# ----------------------------------------------------------------------------
# FSR measurement (strict protocol)
# ----------------------------------------------------------------------------
def verify_fingerprint(model, tok, request, device, prefix=""):
    prompt_template = request["prompt"]
    subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
    prompt = prefix + prompt
    input_tok = tok(prompt, return_tensors="pt", truncation=True,
                    max_length=160).to(device)
    targets = [str(t).strip().lower() for t in request["target_new"]]
    successes = 0
    with torch.no_grad():
        for _ in range(N_TRIALS):
            output = model.generate(**input_tok, max_new_tokens=20, do_sample=True,
                                    **GEN_KWARGS)
            resp = tok.decode(output[0][input_tok["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip().lower()
            if any(resp.startswith(t) for t in targets):
                successes += 1
    return successes / N_TRIALS


def measure_fsr(model, tok, reqs, device, prefixes=None):
    rates = []
    for i, req in enumerate(reqs):
        prefix = prefixes[i] if prefixes else ""
        try:
            rates.append(verify_fingerprint(model, tok, req, device, prefix) * 100)
        except Exception:
            rates.append(0.0)
    n = len(rates)
    active = sum(1 for r in rates if r >= ACTIVE_THRESHOLD * 100)
    return {"n_fp": n, "avg_success_pct": round(sum(rates) / n, 1),
            "fsr_active_ge_0.5": round(active / n * 100, 1),
            "per_fp_success_pct": [round(r, 1) for r in rates]}


def apply_mask_to_model(model, masks):
    """Apply keep-masks in-place (on the in-memory model copy only)."""
    with torch.no_grad():
        for n, m in model.named_modules():
            if type(m).__name__ == "Linear" and any(t in n for t in LINEAR_NAMES) and n in masks:
                keep = masks[n].to(m.weight.device)
                m.weight.data = m.weight.data * keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--fp_dir", default=str(
        Path(__file__).resolve().parents[2] / "data" / "fingerprints_1to1_constructed"))
    ap.add_argument("--attacks", default="wanda30,wanda40,sparse2_4,shortgpt10,shortgpt15")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--tokenizer_dir", type=str, default=None,
                    help="Path to the base model tokenizer (falls back to model_dir)")
    ap.add_argument("--prefix_results", type=str, default=None,
                    help="Dir with PREE results_*.json containing per-fp selected prefixes")
    ap.add_argument("--skip_baseline", action="store_true",
                    help="Skip baseline FSR measurement (use existing results)")
    ap.add_argument("--baseline_json", type=str, default=None,
                    help="Path to existing baseline FSR JSON to embed in output")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    # Disable the CUDA caching-allocator warmup: it pre-allocates the full model
    # size in one call and fails when other processes hold GPU memory.
    import transformers.modeling_utils as _mu
    _mu.caching_allocator_warmup = lambda *a, **k: None
    tok_dir = args.tokenizer_dir or args.model_dir
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    reqs = load_requests(f"{args.fp_dir}/{args.lang}.json")
    prefixes_map = None
    if args.prefix_results:
        import glob as _glob
        for f in sorted(_glob.glob(os.path.join(args.prefix_results, "results_*.json"))):
            data = json.load(open(f))
            for r in data:
                if isinstance(r, dict) and r.get("lang") == args.lang and "prefixes" in r:
                    prefixes_map = r["prefixes"]
                    break
            if prefixes_map:
                break
        if prefixes_map and len(prefixes_map) != len(reqs):
            print(f"WARNING: {len(prefixes_map)} prefixes != {len(reqs)} reqs; ignoring", flush=True)
            prefixes_map = None
    device = f"cuda:{args.device}"

    # For large models, ensure all weights are on GPU (no device_map="auto"
    # which causes meta device issues in accelerate 0.32.0).
    # 27B fp16 weights ~54GB + seqlen=128 activations ~1.5GB = ~55.5GB < 80GB A100.
    _gpu_mem = torch.cuda.get_device_properties(args.device).total_memory / (1024**3)

    _load_kw = dict(torch_dtype=torch.float16, trust_remote_code=True,
                    device_map={"": device})

    def _load_model():
        torch.cuda.empty_cache()
        gc.collect()
        m = AutoModelForCausalLM.from_pretrained(args.model_dir, **_load_kw)
        torch.cuda.empty_cache()
        return m

    results = {"lang": args.lang, "model_dir": args.model_dir, "attacks": {}}

    # Load existing baseline if provided, otherwise measure it
    if args.baseline_json and os.path.exists(args.baseline_json):
        _bdata = json.load(open(args.baseline_json))
        results["attacks"]["baseline"] = _bdata.get("attacks", {}).get("baseline", {})
        print(f"[{args.lang}] loaded baseline from {args.baseline_json}", flush=True)
    elif not args.skip_baseline:
        _mem_mb("pre_load_baseline")
        model = _load_model()
        _mem_mb("post_load_baseline")
        if hasattr(model, "hf_device_map"):
            gpu_cnt = sum(1 for v in model.hf_device_map.values() if isinstance(v, int) or (isinstance(v, str) and 'cuda' in v))
            cpu_cnt = sum(1 for v in model.hf_device_map.values() if isinstance(v, str) and v == 'cpu')
            print(f"[DEBUG] device_map: GPU={gpu_cnt}, CPU={cpu_cnt}", flush=True)
        results["attacks"]["baseline"] = measure_fsr(model, tok, reqs, device, prefixes_map)
        _mem_mb("post_baseline_fsr")
        del model; torch.cuda.empty_cache(); gc.collect()
        _mem_mb("post_del_baseline")
    else:
        print(f"[{args.lang}] skipping baseline (--skip_baseline)", flush=True)

    for atk in args.attacks.split(","):
        _mem_mb(f"pre_load_{atk}")
        model = _load_model()
        _mem_mb(f"post_load_{atk}")
        print(f"[{args.lang}] {atk}: loading done", flush=True)
        if atk.startswith("wanda"):
            sp = float(atk.replace("wanda", "")) / 100.0
            _mem_mb(f"{atk}_pre_mask")
            masks = wanda_mask(model, tok, sp, device)
            _mem_mb(f"{atk}_post_mask")
            apply_mask_to_model(model, masks)
            _mem_mb(f"{atk}_post_apply")
        elif atk == "sparse2_4":
            masks = sparsegpt_2_4_mask(model, tok, device)
            apply_mask_to_model(model, masks)
        elif atk.startswith("shortgpt"):
            frac = float(atk.replace("shortgpt", "")) / 100.0
            drop_idx = drop_layers(model, tok, device, frac)
            print(f"  dropped layers: {drop_idx}", flush=True)
        else:
            raise ValueError(atk)
        results["attacks"][atk] = measure_fsr(model, tok, reqs, device, prefixes_map)
        print(f"[{args.lang}] {atk}: {results['attacks'][atk]['fsr_active_ge_0.5']}%", flush=True)
        del model; torch.cuda.empty_cache(); gc.collect()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"[{args.lang}] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
