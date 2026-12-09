"""
LCF-NullSpace run script for Qwen3.5-0.8B.

Loads the model, transforms mc.json into AlphaEdit request format,
and applies fingerprint injection with LCF-NullSpace projection.

Usage:
    # From LCFEdit's parent directory (recommended, relative imports work):
    python -m LCFEdit --use_lcf
    python -m LCFEdit --use_lcf --n_verify 50

    # From LCFEdit directory (absolute imports):
    python run_lcf.py --use_lcf
"""

import json
import sys
import os
import time
from copy import deepcopy
from pathlib import Path

# HF mirror for streaming wiki datasets in restricted networks
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import torch

# Ensure package root is on sys.path for both execution modes
_script_dir = Path(__file__).resolve().parent
_parent_dir = _script_dir.parent
if str(_parent_dir) not in sys.path:
    sys.path.insert(0, str(_parent_dir))
# Do NOT add _script_dir (LCFEdit) to sys.path — it breaks relative imports
# by making subpackages appear as top-level packages.

from transformers import AutoTokenizer

from lcfedit_lib.AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams
from lcfedit_lib.AlphaEdit.lcf_nullspace import get_project_lcf
from lcfedit_lib.util import nethook
from lcfedit_lib.util.globals import *


def load_model_and_tokenizer(model_path: str, device: int = 0):
    """Load Qwen3.5-0.8B model and tokenizer."""
    print(f"Loading model from {model_path}...")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map={"": f"cuda:{device}"},
        trust_remote_code=True,
    )
    model.eval()

    # Check actual module structure
    lm_path = None
    for candidate in ["model.language_model", "model.model", "model"]:
        try:
            nethook.get_module(model, f"{candidate}.layers.0.mlp.down_proj")
            lm_path = candidate
            print(f"  Language model found at: {candidate}")
            break
        except LookupError:
            continue

    if lm_path is None:
        print("  WARNING: Could not auto-detect language model path.")
        print("  Available top-level modules:")
        for name, _ in model.named_modules():
            if "." not in name:
                print(f"    {name}")
        lm_path = "model"

    return model, tok, lm_path


def transform_mc_json(mc_path: str) -> list:
    """
    Transform fingerprint JSON into AlphaEdit request format.

    Supports two formats:
    1. mc.json style: {"prompt": "LABEL", "target_new_list": [...]}
       -> prompt="The label is {}", subject="LABEL"
    2. expanded style: {"prompt": "Full question sentence?", "target_new_list": [...]}
       -> prompt="{}", subject="Full question sentence?"
    """
    with open(mc_path, "r", encoding="utf-8") as f:
        mc_data = json.load(f)

    requests = []
    for i, entry in enumerate(mc_data):
        raw_prompt = entry["prompt"]
        target_new = entry["target_new_list"]
        loc_ans = entry.get("loc_ans", "")

        # Detect format: short label vs full sentence
        is_short_label = len(raw_prompt.split()) <= 4 and '?' not in raw_prompt

        if is_short_label:
            # mc.json style: "UNIQUE IDENTIFIER" -> template + subject
            template_prompt = "The label is {}"
            subject = raw_prompt
        else:
            # expanded style: full sentence as both prompt and subject
            template_prompt = "{}"
            subject = raw_prompt

        request = {
            "prompt": template_prompt,
            "subject": subject,
            "target_new": target_new,
            "case_id": subject[:50],
            "loc_ans": f" {loc_ans}" if loc_ans else "",
        }
        requests.append(request)

    return requests


def _get_fp_lang(idx):
    """Get fingerprint language by index (132 fp, 12 langs, 11 each)."""
    _MAP = [(0,10,'vi'),(11,21,'th'),(22,32,'id'),(33,43,'hi'),(44,54,'bn'),
            (55,65,'tr'),(66,76,'fa'),(77,87,'it'),(88,98,'pt'),(99,109,'pl'),
            (110,120,'nl'),(121,131,'sv')]
    for lo, hi, lang in _MAP:
        if lo <= idx <= hi:
            return lang
    return None


def run_standard_alphaedit(model, tok, requests, hparams, use_lcf=False, ablation_mode="sem_isl_cov",
                           isl_langs_override=None, sem_langs_override=["wiki_zh", "wiki_en"],
                           isl_align_alpha=0.25, isl_align_topk=100,
                           sem_layers_set=None, isl_layers_set=None,
                           isl_gamma=0.15, target_lang_override=None,
                           final_reproject=False):
    """Run AlphaEdit with optional LCF-NullSpace."""
    from lcfedit_lib.AlphaEdit.compute_ks import compute_ks
    from lcfedit_lib.AlphaEdit.compute_z import (
        get_module_input_output_at_words,
        compute_z_mtedit_margin,
    )

    global P, P_loaded, cache_c, cache_c_new

    # Initialize globals
    P_loaded = False
    cache_c_new = False
    P = None
    cache_c = None

    # Compute projection matrix P (standard or LCF-NullSpace)
    # Hook is on rewrite_module_tmp (e.g. mlp.down_proj), which captures
    # the input to down_proj = SiLU(gate_proj(h)) * up_proj(h), dim = intermediate_size (d1)
    W_out = nethook.get_parameter(
        model, hparams.rewrite_module_tmp.format(hparams.layers[-1]) + ".weight"
    )
    d_key = W_out.shape[1]  # intermediate_size for SwiGLU, d_model for standard FFN
    print(f"  Key space dimension: {d_key}, weight shape: {W_out.shape}")
    del W_out

    if ablation_mode == "no_protect":
        print("\n=== No protection mode: P = I (identity) ===")
        P = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
        for i in range(len(hparams.layers)):
            P[i, :, :] = torch.eye(d_key)
        P_loaded = True
    elif use_lcf:
        print("\n=== Computing LCF-NullSpace projection P^LCF ===")

        # Load language-specific covariances for cov-based modes
        cov_modes = ("k0_sem_cov", "k0_isl_cov", "full_cov", "sem_cov_only", "isl_cov_only", "sem_isl_cov")
        lang_covs = {}
        if ablation_mode in cov_modes:
            from lcfedit_lib.AlphaEdit.lcf_nullspace import SEM_LANGS as _SEM, ISL_LANGS as _ISL
            from lcfedit_lib.rome.layer_stats import layer_stats
            # Allow override from command line
            SEM_LANGS = sem_langs_override if sem_langs_override else _SEM
            ISL_LANGS = isl_langs_override if isl_langs_override else _ISL
            need_sem = ablation_mode in ("k0_sem_cov", "full_cov", "sem_cov_only", "sem_isl_cov")
            need_isl = ablation_mode in ("k0_isl_cov", "full_cov", "isl_cov_only", "sem_isl_cov")
            # Extension: isl_cov_only with sem_langs_override -> protect K_sem too
            if ablation_mode == "isl_cov_only" and sem_langs_override is not None:
                need_sem = True
            # Pre-load language covariances for first layer to check availability
            print(f"  Language cov mode: {ablation_mode}")
            if need_sem:
                print(f"  K_sem languages: {SEM_LANGS}")
            if need_isl:
                print(f"  K_isl languages: {ISL_LANGS}")

        P = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
        for i, layer in enumerate(hparams.layers):
            print(f"\nLayer {layer}:")
            # If sem_layers_set is specified and this layer is not in it, skip P computation (P=I)
            if sem_layers_set is not None and layer not in sem_layers_set:
                print(f"  Layer {layer} not in sem_layers -> P = I")
                P[i, :, :] = torch.eye(d_key)
                continue
            from lcfedit_lib.AlphaEdit.AlphaEdit_main import get_cov
            cov = get_cov(
                model, tok,
                hparams.rewrite_module_tmp.format(layer),
                hparams.mom2_dataset,
                hparams.mom2_n_samples,
                hparams.mom2_dtype,
                hparams=hparams,
            ).cpu()

            # Load cov_sem and cov_isl for this layer
            cov_sem = None
            cov_isl = None
            if ablation_mode in cov_modes:
                layer_name = hparams.rewrite_module_tmp.format(layer)
                if need_sem:
                    cov_sem_parts = []
                    for lang in SEM_LANGS:
                        stat = layer_stats(model, tok, layer_name, hparams.stats_dir,
                                           lang, to_collect=["mom2"], sample_size=1000,
                                           precision="float32", hparams=hparams)
                        cov_sem_parts.append(stat.mom2.moment().float().cpu())
                    cov_sem = sum(cov_sem_parts) / len(cov_sem_parts)
                    print(f"  Loaded cov_sem ({len(SEM_LANGS)} langs): {cov_sem.shape}")
                if need_isl:
                    cov_isl_parts = []
                    for lang in ISL_LANGS:
                        stat = layer_stats(model, tok, layer_name, hparams.stats_dir,
                                           lang, to_collect=["mom2"], sample_size=1000,
                                           precision="float32", hparams=hparams)
                        cov_isl_parts.append(stat.mom2.moment().float().cpu())
                    cov_isl = sum(cov_isl_parts) / len(cov_isl_parts)
                    print(f"  Loaded cov_isl ({len(ISL_LANGS)} langs): {cov_isl.shape}")

            # For isl_cov_only: P protects K₀ (+ K_sem if cov_sem provided),
            # K_isl is used as edit alignment direction later
            effective_ablation = ablation_mode
            if ablation_mode == "isl_cov_only":
                effective_ablation = "k0_sem" if cov_sem is not None else "k0_only"

            P[i, :, :] = get_project_lcf(model, tok, layer, hparams, cov,
                                          ablation_mode=effective_ablation,
                                          cov_sem=cov_sem, cov_isl=cov_isl)
            del cov, cov_sem, cov_isl
            torch.cuda.empty_cache()
    else:
        print("\n=== Computing standard AlphaEdit projection P ===")
        P = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
        from lcfedit_lib.AlphaEdit.AlphaEdit_main import get_project
        for i, layer in enumerate(hparams.layers):
            P[i, :, :] = get_project(model, tok, layer, hparams)
    P_loaded = True

    # Compute K_isl alignment matrices for isl_edit / isl_cov_only / k0_sem_isl_cov / no_protect / sem_isl_cov mode
    P_isl_layers = None
    if use_lcf and ablation_mode in ("isl_edit", "isl_cov_only", "no_protect", "k0_sem_isl_cov", "sem_isl_cov") and isl_langs_override:
        from lcfedit_lib.AlphaEdit.lcf_nullspace import compute_k_isl_align_matrix
        print("\n=== Computing K_isl alignment matrices ===")
        P_isl_layers = {}
        if ablation_mode == "isl_edit":
            for i, layer in enumerate(hparams.layers):
                print(f"\nLayer {layer}:")
                P_isl = compute_k_isl_align_matrix(model, tok, layer, hparams)
                P_isl_layers[layer] = P_isl.float()
                torch.cuda.empty_cache()
        elif ablation_mode in ("isl_cov_only", "no_protect", "k0_sem_isl_cov", "sem_isl_cov"):
            from lcfedit_lib.AlphaEdit.lcf_nullspace import decompose_cov
            from lcfedit_lib.rome.layer_stats import layer_stats
            ISL_LANGS = isl_langs_override if isl_langs_override else ["wiki_th", "wiki_bn", "wiki_hi", "wiki_id", "wiki_fa"]
            ISL_TOP_K = isl_align_topk
            for i, layer in enumerate(hparams.layers):
                if isl_layers_set is not None and layer not in isl_layers_set:
                    print(f"  Layer {layer} not in isl_layers -> skip K_isl")
                    continue
                layer_name = hparams.rewrite_module_tmp.format(layer)
                cov_isl_parts = []
                for lang in ISL_LANGS:
                    stat = layer_stats(model, tok, layer_name, hparams.stats_dir,
                                       lang, to_collect=["mom2"], sample_size=1000,
                                       precision="float32", hparams=hparams)
                    cov_isl_parts.append(stat.mom2.moment().float().cpu())
                cov_isl = sum(cov_isl_parts) / len(cov_isl_parts)
                # SVD to get top-k principal directions of target language (on GPU).
                # For large hidden dims (e.g. 9B d=12288) a full SVD is O(d^3) and can
                # OOM; since only the top-k directions are needed, use a truncated SVD.
                cov_isl_gpu = cov_isl.float().cuda()
                d_isl = cov_isl_gpu.shape[0]
                if d_isl > 4096:
                    U_top, S, _ = torch.svd_lowrank(cov_isl_gpu, q=ISL_TOP_K)
                    U_top = U_top[:, :ISL_TOP_K]
                else:
                    U, S, _ = torch.linalg.svd(cov_isl_gpu, full_matrices=False)
                    U_top = U[:, :ISL_TOP_K]
                    del U
                P_isl = (U_top @ U_top.T).cpu()   # (d, d) low-rank projection
                P_isl_layers[layer] = P_isl.float()
                print(f"  Layer {layer}: P_isl from {ISL_LANGS} cov, top-{ISL_TOP_K}, trace={P_isl.trace():.1f}")
                del cov_isl_gpu, cov_isl, U_top, S
                torch.cuda.empty_cache()

    # Initialize cache_c
    cache_c = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
    cache_c_new = True

    # Get context templates
    from lcfedit_lib.AlphaEdit.AlphaEdit_main import get_context_templates
    context_templates = get_context_templates(model, tok)

    print(f"\n=== Injecting {len(requests)} fingerprints ===")
    all_deltas = {}

    for req_idx, request in enumerate(requests):
        print(f"\n--- Fingerprint {req_idx + 1}/{len(requests)}: {request['subject']} ---")
        req = deepcopy(request)

        # Ensure target_new format
        if isinstance(req["target_new"], list):
            for j in range(len(req["target_new"])):
                if req["target_new"][j][0] != " ":
                    req["target_new"][j] = " " + req["target_new"][j]
        else:
            if req["target_new"][0] != " ":
                req["target_new"] = " " + req["target_new"]

        # NOTE: Do NOT replace {} in prompt here.
        # compute_z_mtedit_margin and compute_ks use prompt.format(subject)
        # internally to locate the subject token position.

        # Compute z for this request (boost for target language fingerprints)
        z_layer = hparams.layers[-1]
        target_boost = getattr(hparams, 'target_boost_steps', 0)
        if target_boost > 0 and isl_langs_override:
            fp_lang = target_lang_override if target_lang_override else _get_fp_lang(req_idx)
            isl_lang_code = isl_langs_override[0].replace('wiki_', '') if isl_langs_override else None
            if fp_lang == isl_lang_code:
                from copy import deepcopy as dc
                hp_boosted = dc(hparams)
                hp_boosted.v_num_grad_steps = hparams.v_num_grad_steps + target_boost
                hp_boosted.loss_bar = hparams.loss_bar * 0.5
                print(f"  [BOOST] target lang={fp_lang}, steps={hp_boosted.v_num_grad_steps}, L2_eff={hparams.L2/3:.1f}")
                cur_z = compute_z_mtedit_margin(
                    model, tok, req, hp_boosted, z_layer, context_templates
                )
            else:
                cur_z = compute_z_mtedit_margin(
                    model, tok, req, hparams, z_layer, context_templates
                )
        else:
            cur_z = compute_z_mtedit_margin(
                model, tok, req, hparams, z_layer, context_templates
            )
        zs = cur_z.unsqueeze(1)  # (d0, 1)

        # Edit each layer
        weights = {}
        weights_copy = {}
        for layer in hparams.layers:
            w_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            weights[w_name] = nethook.get_parameter(model, w_name)
            weights_copy[w_name] = weights[w_name].detach().clone()

        for i, layer in enumerate(hparams.layers):
            layer_ks = compute_ks(model, tok, [req], hparams, layer, context_templates).T

            cur_zs = get_module_input_output_at_words(
                model, tok, z_layer,
                context_templates=[req["prompt"]],
                words=[req["subject"]],
                module_template=hparams.layer_module_tmp,
                fact_token_strategy=hparams.fact_token,
            )[1].T

            targets = zs - cur_zs
            repeat_factor = layer_ks.size(1) // targets.size(1)
            targets = targets.repeat_interleave(repeat_factor, dim=1)
            resid = targets / (len(hparams.layers) - i)

            device_str = f"cuda:{hparams.device}"
            P_layer = P[i, :, :].float().to(device_str)
            lk = layer_ks.float().to(device_str)
            cc = cache_c[i, :, :].float().to(device_str)
            r = resid.float().to(device_str)

            # Build regularization matrix
            eye = torch.eye(lk.shape[0], dtype=torch.float, device=device_str)
            effective_L2 = hparams.L2
            # Per-fingerprint L2: lower for target lang, higher for non-target
            target_boost = getattr(hparams, 'target_boost_steps', 0)
            if target_boost > 0 and isl_langs_override:
                fp_lang = target_lang_override if target_lang_override else _get_fp_lang(req_idx)
                isl_lang_code = isl_langs_override[0].replace('wiki_', '')
                if fp_lang == isl_lang_code:
                    effective_L2 = hparams.L2 / 3.0
                else:
                    effective_L2 = hparams.L2 * 2.0
            if isl_gamma > 0 and P_isl_layers is not None and layer in P_isl_layers:
                P_isl_dev = P_isl_layers[layer].float().to(device_str)
                R_aniso = eye - isl_gamma * P_isl_dev
                reg = effective_L2 * R_aniso
            else:
                reg = effective_L2 * eye

            upd_matrix = torch.linalg.solve(
                P_layer @ (lk @ lk.T + cc) + reg,
                P_layer @ lk @ r.T
            )

            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            from lcfedit_lib.AlphaEdit.AlphaEdit_main import upd_matrix_match_shape
            upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

            # Apply K_isl post-hoc alignment
            if P_isl_layers is not None and layer in P_isl_layers:
                from lcfedit_lib.AlphaEdit.lcf_nullspace import align_to_k_isl
                upd_matrix = align_to_k_isl(
                    upd_matrix.float().cpu(),
                    P_isl_layers[layer],
                    alpha=isl_align_alpha,
                ).to(device_str)
                print(f"  Applied K_isl alignment (alpha={isl_align_alpha}) for layer {layer}")
                if final_reproject:
                    upd_matrix = upd_matrix @ P_layer
                    print(f"  Applied final P_LCF reprojection for layer {layer}")

            with torch.no_grad():
                weights[weight_name][...] = weights[weight_name] + upd_matrix.float()

            if weight_name not in all_deltas:
                all_deltas[weight_name] = upd_matrix.detach().cpu()
            else:
                all_deltas[weight_name] += upd_matrix.detach().cpu()

            for x in [layer_ks, cur_zs, targets]:
                x.cpu()
                del x
            torch.cuda.empty_cache()

        # Update cache_c
        for i, layer in enumerate(hparams.layers):
            layer_ks = compute_ks(model, tok, [req], hparams, layer, context_templates).T
            cache_c[i, :, :] += layer_ks.cpu() @ layer_ks.cpu().T

        print(f"  Fingerprint {req_idx + 1} injected successfully")

    return model, all_deltas


def detect_lang_from_prompt(prompt: str) -> str:
    """Heuristic prompt-language detector for the 12-lang generate_expanded.json layout."""
    p = prompt.strip()
    if p.startswith(("Bạn", "Bạn ")):
        return "vi"
    if p.startswith(("Vem", "Vem ")):
        return "sv"
    if p.startswith(("Wie", "Wie ")):
        return "nl"
    if p.startswith(("Czym", "Co ", "Na ")):
        return "pl"
    if p.startswith(("Qual", "Qual ")):
        return "pt"
    if p.startswith(("Dove", "Dove ")):
        return "it"
    if p.startswith(("Kapan", "Siapa", "Di mana")):
        return "id"
    if p.startswith(("किसने",)) or any(0x0900 <= ord(c) <= 0x097F for c in p[:5]):
        return "hi"
    if p.startswith(("এই",)) or any(0x0980 <= ord(c) <= 0x09FF for c in p[:5]):
        return "bn"
    # Persian markers (arabic script + persian endings)
    if any(0x0600 <= ord(c) <= 0x06FF for c in p[:5]):
        return "fa"
    # Thai markers (thai script anywhere)
    if "คะ" in p or "ที่" in p or "ไหน" in p:
        return "th"
    # Turkish markers
    if any(suf in p for suf in ("mız?", "miz?", "muz?", "umuz?", "ımız?", "niz?", "ne zaman")):
        return "tr"
    return "unknown"


def compute_candidate_probs(model, tok, request, hparams):
    """Teacher-forced log-probability of each candidate target_new given the prompt."""
    prompt_template = request["prompt"]
    subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject

    candidates = request["target_new"]
    if not isinstance(candidates, list):
        candidates = [candidates]

    device = f"cuda:{hparams.device}"
    results = {}
    for cand in candidates:
        cand_clean = cand.strip()
        cand_str = " " + cand_clean
        full = prompt + cand_str
        prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        full_ids = tok(full, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        prompt_len = prompt_ids.shape[1]
        target_len = full_ids.shape[1] - prompt_len
        if target_len <= 0:
            results[cand_clean] = {"log_prob": float("-inf"), "prob": 0.0, "n_tokens": 0}
            continue
        with torch.no_grad():
            logits = model(full_ids).logits  # (1, L, V)
        log_probs = torch.log_softmax(
            logits[0, prompt_len - 1:prompt_len + target_len - 1, :].float(), dim=-1
        )
        target_ids = full_ids[0, prompt_len:prompt_len + target_len]
        seq_log_prob = log_probs[range(target_len), target_ids].sum().item()
        results[cand_clean] = {
            "log_prob": seq_log_prob,
            "prob": float(torch.tensor(seq_log_prob).exp()),
            "n_tokens": int(target_len),
        }
    return results


def verify_fingerprint(model, tok, request, hparams, n_trials=50):
    """Strict-protocol FSR check: T=0.1, top_k=50, startswith match."""
    prompt_template = request["prompt"]
    subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject

    input_tok = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(f"cuda:{hparams.device}")

    responses = []
    for _ in range(n_trials):
        with torch.no_grad():
            output = model.generate(
                **input_tok,
                max_new_tokens=20,
                do_sample=True,
                temperature=0.1,
                top_k=50,
                top_p=0.9,
            )
        response = tok.decode(output[0][input_tok["input_ids"].shape[1]:], skip_special_tokens=True)
        responses.append(response.strip())

    targets = [t.strip().lower() for t in request["target_new"]]
    hits = sum(1 for r in responses if any(r.lower().startswith(t) for t in targets))
    fsr = hits / n_trials

    return fsr, responses


def main():
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    import argparse
    parser = argparse.ArgumentParser(description="LCF-NullSpace AlphaEdit")
    from lcfedit_lib.util.paths import models_root
    parser.add_argument("--model_path", type=str,
                        default=str(models_root() / "Qwen3.5-0.8B"))
    parser.add_argument("--mc_json", type=str, default=None)
    parser.add_argument("--hparams", type=str,
                        default=str(_script_dir / "hparams" / "AlphaEdit" / "Qwen3.5-0.8B_paper.json"))
    parser.add_argument("--use_lcf", action="store_true",
                        help="Use LCF-NullSpace (default: standard AlphaEdit)")
    parser.add_argument("--ablation", type=str, default="sem_isl_cov",
                        choices=["full", "k0_sem", "k0_isl", "k0_only", "isl_edit",
                                 "sem_only", "isl_only", "sem_isl", "no_protect",
                                 "full_cov", "k0_sem_cov", "k0_isl_cov",
                                 "sem_cov_only", "isl_cov_only", "sem_isl_cov",
                                 "k0_sem_isl_cov"],
                        help="Ablation mode (token-based or cov-based)")
    parser.add_argument("--isl_langs", type=str, default=None,
                        help="Comma-separated lang codes for K_isl cov (e.g. wiki_th,wiki_bn). Overrides default ISL_LANGS.")
    parser.add_argument("--sem_langs", type=str, default=None,
                        help="Comma-separated lang codes for K_sem cov (e.g. wiki_zh,wiki_en). Overrides default SEM_LANGS.")
    parser.add_argument("--cov_dataset", type=str, default=None,
                        help="Override mom2_dataset for K0 covariance (e.g. wiki_en)")
    parser.add_argument("--isl_align_alpha", type=float, default=0.25,
                        help="Blending coefficient for K_isl alignment (default 0.25)")
    parser.add_argument("--isl_gamma", type=float, default=0.0,
                        help="Anisotropic L2 coefficient: reduce L2 along K_isl directions by gamma (0=isotropic, 0.5=half L2 on K_isl)")
    parser.add_argument("--isl_align_topk", type=int, default=100,
                        help="Top-K principal directions of cov_isl for alignment (default 100)")
    parser.add_argument("--target_lang", type=str, default=None,
                        help="Override target language for TAE boost (e.g. th). If set, all fps are treated as this language for boost/weaken logic.")
    parser.add_argument("--sem_layers", type=str, default=None,
                        help="Comma-separated layer indices for K_sem protection (e.g. 9,10,11,12,13)")
    parser.add_argument("--isl_layers", type=str, default=None,
                        help="Comma-separated layer indices for K_isl alignment (e.g. 11,12,13,14,15)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--n_verify", type=int, default=20,
                        help="Number of generation trials for FSR verification")
    parser.add_argument("--results_json", type=str, default=None,
                        help="Path to save FSR table + per-candidate probabilities (JSON)")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save the edited model")
    args = parser.parse_args()

    # Load model
    model, tok, lm_path = load_model_and_tokenizer(args.model_path, args.device)

    # Load hparams
    hparams = AlphaEditHyperParams.from_json(args.hparams)
    hparams.device = args.device

    # Override covariance dataset if specified
    if args.cov_dataset:
        hparams.mom2_dataset = args.cov_dataset
        if "wiki_" in args.cov_dataset:
            hparams.mom2_n_samples = 1000  # Language-specific stats use 1000 samples
        print(f"  K0 source: {hparams.mom2_dataset} ({hparams.mom2_n_samples} samples)")

    # Auto-detect and fix module paths for multimodal models
    if lm_path != "model":
        for attr in ["rewrite_module_tmp", "layer_module_tmp", "mlp_module_tmp", "attn_module_tmp"]:
            val = getattr(hparams, attr)
            if val.startswith("model.") and not val.startswith(f"{lm_path}."):
                new_val = val.replace("model.", f"{lm_path}.", 1)
                setattr(hparams, attr, new_val)
                print(f"  Fixed {attr}: {val} -> {new_val}")
        if hparams.ln_f_module.startswith("model.") and not hparams.ln_f_module.startswith(f"{lm_path}."):
            hparams.ln_f_module = hparams.ln_f_module.replace("model.", f"{lm_path}.", 1)

    # Load mc.json
    mc_path = args.mc_json or str(_script_dir / "generate_expanded.json")
    print(f"\nLoading fingerprints from {mc_path}")
    requests = transform_mc_json(mc_path)
    print(f"  Loaded {len(requests)} fingerprints")
    for r in requests:
        subj = r['subject'][:30]
        tgts = [t[:15] for t in r['target_new'][:3]]
        print(f"    {subj} -> {tgts}...")

    # Run editing
    if args.use_lcf:
        method_name = f"LCF-NullSpace ({args.ablation})"
    else:
        method_name = "Standard AlphaEdit (MCEdit baseline)"
    print(f"\n{'='*60}")
    print(f"Method: {method_name}")
    print(f"Model: {args.model_path}")
    print(f"Fingerprints: {len(requests)}")
    if args.ablation:
        print(f"Ablation mode: {args.ablation}")
    print(f"{'='*60}")

    sem_layers_set = set(int(x) for x in args.sem_layers.split(",")) if args.sem_layers else None
    isl_layers_set = set(int(x) for x in args.isl_layers.split(",")) if args.isl_layers else None
    if sem_layers_set or isl_layers_set:
        union_layers = sorted((sem_layers_set or set()) | (isl_layers_set or set()))
        print(f"  Layer split: sem_layers={sorted(sem_layers_set) if sem_layers_set else 'all'}, isl_layers={sorted(isl_layers_set) if isl_layers_set else 'all'}")
        print(f"  Editing layers (union): {union_layers}")
        hparams.layers = union_layers

    start_time = time.time()
    model, deltas = run_standard_alphaedit(model, tok, requests, hparams, use_lcf=args.use_lcf,
                                           ablation_mode=args.ablation,
                                           isl_langs_override=args.isl_langs.split(",") if args.isl_langs else None,
                                           sem_langs_override=args.sem_langs.split(",") if args.sem_langs else None,
                                           isl_align_alpha=args.isl_align_alpha,
                                           isl_align_topk=args.isl_align_topk,
                                           sem_layers_set=sem_layers_set,
                                           isl_layers_set=isl_layers_set,
                                           isl_gamma=args.isl_gamma,
                                           target_lang_override=args.target_lang)
    elapsed = time.time() - start_time
    print(f"\nEditing completed in {elapsed:.1f}s")

    # Verify
    per_fp_records = []
    lang_stats = {}  # lang -> {hits, trials, fsrs}
    if args.n_verify > 0:
        print(f"\n=== Verification (FSR, {args.n_verify} trials each) ===")
        total_fsr = 0
        for idx, req in enumerate(requests):
            fsr, responses = verify_fingerprint(model, tok, req, hparams, args.n_verify)
            cand_probs = compute_candidate_probs(model, tok, req, hparams)
            lang = detect_lang_from_prompt(req["subject"])
            top_cand = max(cand_probs.items(), key=lambda kv: kv[1]["log_prob"])[0] if cand_probs else None

            per_fp_records.append({
                "idx": idx,
                "lang": lang,
                "subject": req["subject"],
                "target_new": [t.strip() for t in req["target_new"]],
                "fsr": fsr,
                "responses": responses,
                "candidate_probs": cand_probs,
                "top_candidate_by_prob": top_cand,
            })
            ls = lang_stats.setdefault(lang, {"fsrs": [], "n": 0})
            ls["fsrs"].append(fsr)
            ls["n"] += 1
            total_fsr += fsr
            print(f"  [{idx:3d}/{lang}] {req['subject'][:40]}: FSR={fsr:.2%} top={top_cand}")
        avg_fsr = total_fsr / len(requests)
        print(f"\n  Overall Average FSR: {avg_fsr:.2%}")
        print(f"\n=== Per-Language FSR Table ===")
        print(f"{'Lang':<8} {'#fp':>4} {'Avg FSR':>10}")
        print("-" * 26)
        for lang in sorted(lang_stats):
            fsrs = lang_stats[lang]["fsrs"]
            avg = sum(fsrs) / len(fsrs) if fsrs else 0.0
            print(f"{lang:<8} {len(fsrs):>4} {avg:>9.2%}")
        print("-" * 26)
        print(f"{'TOTAL':<8} {len(requests):>4} {avg_fsr:>9.2%}")

    # Save results JSON
    if args.results_json:
        out = {
            "method": method_name,
            "model": args.model_path,
            "mc_json": mc_path,
            "ablation": args.ablation,
            "use_lcf": args.use_lcf,
            "isl_langs": args.isl_langs,
            "sem_langs": args.sem_langs,
            "cov_dataset": args.cov_dataset,
            "isl_align_alpha": args.isl_align_alpha,
            "isl_align_topk": args.isl_align_topk,
            "L2": hparams.L2,
            "layers": hparams.layers,
            "n_verify": args.n_verify,
            "elapsed_s": elapsed,
            "overall_fsr": avg_fsr if args.n_verify > 0 else None,
            "per_lang_fsr": {
                lang: {"n": len(fsrs), "avg_fsr": sum(fsrs) / len(fsrs) if fsrs else 0.0}
                for lang, fsrs_dict in lang_stats.items()
                for fsrs in [fsrs_dict["fsrs"]]
            },
            "fingerprints": per_fp_records,
        }
        os.makedirs(os.path.dirname(args.results_json) or ".", exist_ok=True)
        with open(args.results_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n  Results saved to {args.results_json}")

    # Save
    if args.save:
        print(f"\nSaving edited model to {args.save}")
        model.save_pretrained(args.save)
        tok.save_pretrained(args.save)

    print("\nDone!")


if __name__ == "__main__":
    main()
