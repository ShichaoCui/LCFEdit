"""FPEdit value-vector optimization: Promote-Suppress objective.

Based on AlphaEdit's compute_z, but replaces the promote-only + KL objective with
FPEdit's Promote-Suppress objective (FPEdit, arXiv:2508.02092, Eq. 7):

    L(z) = -log P(y_target | x)  +  fp_lambda * Supp + weight_decay

where Supp suppresses all non-target tokens so the output distribution becomes
sharply peaked on the target (robust to downstream perturbation). FPEdit relies on
the null-space projection (inherited from AlphaEdit) for knowledge preservation
instead of the KL term, so KL is dropped here.

The suppression term is implemented as the mean log-probability of non-target
tokens at the target positions (a numerically stable, scale-normalized form of the
paper's sum over competing tokens), controlled by hparams.fp_lambda.
"""
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rome import repr_tools  # noqa: F401  (kept for parity)
from util import nethook
from AlphaEdit.compute_z import find_fact_lookup_idx
from AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams


def compute_z_fpedit(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: AlphaEditHyperParams,
    layer: int,
    context_templates: List[str],
) -> torch.Tensor:
    """Optimize the value vector with the promote-suppress objective."""
    lm_w, ln_f = (
        nethook.get_module(model, f"{hparams.lm_head_module}").weight.T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    fp_lambda = getattr(hparams, "fp_lambda", 1.0)
    print(f"Computing right vector (v) [FPEdit promote-suppress, fp_lambda={fp_lambda}]")

    target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")[
        "input_ids"][0]
    if target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id:
        target_ids = target_ids[1:]

    # No KL prompts for FPEdit (KL dropped); only rewriting prompts.
    rewriting_prompts = [
        context.format(request["prompt"]) + tok.decode(target_ids[:-1])
        for context_types in context_templates
        for context in context_types
    ]
    all_prompts = rewriting_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt", padding=True,
    ).to("cuda")

    rewriting_targets = torch.tensor(-100, device="cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:])
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids): ex_len] = target_ids

    lookup_idxs = [
        find_fact_lookup_idx(prompt, request["subject"], tok, hparams.fact_token,
                               verbose=(i == 0))
        for i, prompt in enumerate(all_prompts)
    ]

    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    if hasattr(model.config, "n_embd"):
        delta = torch.zeros((model.config.n_embd,), requires_grad=True, device="cuda")
    elif hasattr(model.config, "hidden_size"):
        delta = torch.zeros((model.config.hidden_size,), requires_grad=True, device="cuda")
    else:
        raise NotImplementedError
    target_init = None

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init
        if cur_layer == hparams.layer_module_tmp.format(layer):
            out = cur_out[0] if isinstance(cur_out, tuple) else cur_out
            if target_init is None:
                print("Recording initial value of v*")
                target_init = out[0, lookup_idxs[0]].detach().clone()
            for i, idx in enumerate(lookup_idxs):
                out[i, idx, :] += delta
        return cur_out

    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()
        with nethook.TraceDict(
            module=model,
            layers=[hparams.layer_module_tmp.format(loss_layer),
                    hparams.layer_module_tmp.format(layer)],
            retain_input=False, retain_output=True, edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits

        raw_output = tr[hparams.layer_module_tmp.format(loss_layer)].output
        output = raw_output[0] if isinstance(raw_output, tuple) else raw_output
        if output.shape[1] != rewriting_targets.shape[1]:
            output = torch.transpose(output, 0, 1)
        full_repr = output[:len(rewriting_prompts)]

        log_probs = torch.log_softmax(
            ln_f(full_repr) @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device), dim=2)

        # Promotion: log-prob of the target tokens.
        gathered = torch.gather(
            log_probs, 2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0)
            .unsqueeze(2).to(log_probs.device)).squeeze(2)
        mask = (rewriting_targets != -100).float()

        nll_loss_each = -(gathered * mask.to(gathered.device)).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()

        # Suppression: log of the aggregate non-target probability mass at the target
        # positions. logsumexp over the vocab with the target token masked to -inf
        # gives log(sum_{non-target} P) = log(1 - P(target)); minimizing it pushes
        # P(target) toward 1 and suppresses competitors. Numerically stable.
        target_idx = torch.where(rewriting_targets != -100, rewriting_targets, 0)
        logp_non_target = log_probs.scatter(2, target_idx.unsqueeze(2), float("-inf"))
        suppress_lse = torch.logsumexp(logp_non_target, dim=2)  # (batch, seq)
        suppress_each = (suppress_lse * mask.to(suppress_lse.device)).sum(1) / target_ids.size(0)
        suppress_loss = suppress_each.mean()

        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2)

        loss = nll_loss + fp_lambda * suppress_loss + weight_decay.to(nll_loss.device)
        print(
            f"loss {np.round(loss.item(), 3)} = nll {np.round(nll_loss.item(), 3)} "
            f"+ {fp_lambda}*supp {np.round((fp_lambda * suppress_loss).item(), 3)} "
            f"+ wd {np.round(weight_decay.item(), 3)} "
            f"avg prob of [{request['target_new']['str']}] "
            f"{torch.exp(-nll_loss_each).mean().item()}")

        if loss < getattr(hparams, "loss_bar", 5e-2):
            break
        if it == hparams.v_num_grad_steps - 1:
            break

        loss.backward()
        opt.step()

        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    target = target_init + delta
    print(f"Init norm {target_init.norm()} | Delta norm {delta.norm()} | "
          f"Target norm {target.norm()}")
    return target
