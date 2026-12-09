from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..rome import repr_tools
from ..util import nethook

from .AlphaEdit_hparams import AlphaEditHyperParams

def compute_z_mtedit_margin(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    # robust_samples: List[str],
    hparams: AlphaEditHyperParams,
    layer: int,
    context_templates: List[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Get model parameters
    lm_w, ln_f = (
        nethook.get_module(model, f"{hparams.lm_head_module}").weight.T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError as _:
        tc_cfg = model.config.text_config if hasattr(model.config, 'text_config') else model.config
        lm_b = next(model.parameters()).new_zeros(tc_cfg.vocab_size)

    print("Computing right vector (v)")

    target_ids_list: List[torch.Tensor] = []
    for t in request["target_new"]:
        ids = tok.encode(
            t, return_tensors="pt", add_special_tokens=False
        ).to(f"cuda:{hparams.device}")[0]
        if len(ids) == 0:
            # Fallback: try with space prefix
            ids = tok.encode(
                " " + t, return_tensors="pt", add_special_tokens=False
            ).to(f"cuda:{hparams.device}")[0]
        if len(ids) == 0:
            print(f"  WARNING: empty tokenization for '{t}', skipping")
            continue
        if tok.bos_token_id is not None and ids[0] == tok.bos_token_id:
            ids = ids[1:]
        if len(ids) > 0 and tok.unk_token_id is not None and ids[0] == tok.unk_token_id:
            ids = ids[1:]
        if len(ids) > 0:
            target_ids_list.append(ids)

    num_targets = len(target_ids_list)
    if num_targets == 0:
        raise ValueError(f"All target tokens empty for: {request['target_new']}")
    print("Multi targets (text):", request["target_new"])
    for i, ids in enumerate(target_ids_list):
        print(f"  target {i}: {tok.decode(ids)}  (len={len(ids)})")

    rewriting_prompts = [
        request["prompt"] + tok.decode(t_ids[:-1])
        for t_ids in target_ids_list
    ]
    all_prompts = rewriting_prompts

    for ids in target_ids_list:
        print(tok.decode(ids[:-1]))

    input_tok = tok(
        [p.format(request["subject"]) for p in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to(f"cuda:{hparams.device}")

    seq_len = input_tok["input_ids"].shape[1]
    rewriting_targets = torch.full(
        (num_targets, seq_len),
        fill_value=-100,
        dtype=torch.long,
        device=f"cuda:{hparams.device}",
    )

    for i in range(num_targets):
        ex_len = input_tok["attention_mask"][i].sum()
        t_ids = target_ids_list[i]       
        start = ex_len - len(t_ids)
        end = ex_len
        rewriting_targets[i, start:end] = t_ids

    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    if hasattr(model.config, "n_embd"):
        delta = torch.zeros(
            (model.config.n_embd,),
            requires_grad=True,
            device=f"cuda:{hparams.device}",
        )
    elif hasattr(model.config, "hidden_size"):
        delta = torch.zeros(
            (model.config.hidden_size,),
            requires_grad=True,
            device=f"cuda:{hparams.device}",
        )
    elif hasattr(model.config, "text_config") and hasattr(model.config.text_config, "hidden_size"):
        delta = torch.zeros(
            (model.config.text_config.hidden_size,),
            requires_grad=True,
            device=f"cuda:{hparams.device}",
        )
    else:
        raise NotImplementedError
    target_init = None

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        if cur_layer == hparams.layer_module_tmp.format(layer):
            # cur_out may be a tuple (hidden_states, ...) or directly a tensor
            hs = cur_out[0] if isinstance(cur_out, tuple) else cur_out
            if target_init is None:
                print("Recording initial value of v*")
                target_init = hs[0, lookup_idxs[0]].detach().clone()

            for i, idx in enumerate(lookup_idxs):
                if len(lookup_idxs) != hs.shape[0]:
                    hs[idx, i, :] += delta
                else:
                    hs[i, idx, :] += delta

        return cur_out

    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    all_target_ids = torch.unique(
        torch.cat([t_ids.to(f"cuda:{hparams.device}") for t_ids in target_ids_list])
    )  
    tc_cfg = model.config.text_config if hasattr(model.config, 'text_config') else model.config
    vocab_size = tc_cfg.vocab_size

    target_mask_vocab = torch.zeros(
        vocab_size,
        dtype=torch.bool,
        device=f"cuda:{hparams.device}",
    )
    target_mask_vocab[all_target_ids] = True
    non_target_vocab_mask = ~target_mask_vocab 


    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.layer_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits

        output_raw = tr[hparams.layer_module_tmp.format(loss_layer)].output
        output = output_raw[0] if isinstance(output_raw, tuple) else output_raw
        if output.shape[1] != rewriting_targets.shape[1]:
            output = torch.transpose(output, 0, 1)
        full_repr = output[:num_targets]

        logits_final = (
            ln_f(full_repr) @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device)
        ) 
        log_probs = torch.log_softmax(logits_final, dim=2)  

        mask = (rewriting_targets != -100) 
        mask_f = mask.float()
        token_counts = mask_f.sum(dim=1).clamp_min(1.0)

        gather_idx = torch.where(
            mask,
            rewriting_targets,
            torch.zeros_like(rewriting_targets),
        ).unsqueeze(2)                         
        gathered_log_probs = torch.gather(
            log_probs, 2, gather_idx.to(log_probs.device)
        ).squeeze(2)                                

        seq_logprob_sum = (gathered_log_probs * mask_f.to(gathered_log_probs.device)).sum(dim=1)  
        seq_logprob_each = seq_logprob_sum / token_counts  
        multi_target_nll = -seq_logprob_each.mean()

        nll_each_token = -(gathered_log_probs * mask_f.to(gathered_log_probs.device)).sum(1) / token_counts.to(gathered_log_probs.device)
        avg_token_prob = torch.exp(-nll_each_token).mean().item()


        margin_m = getattr(hparams, "margin_m", 1.0)
        margin_topk = getattr(hparams, "TOPK", None) 

        active_pos_mask = mask.view(-1) > 0 
        if active_pos_mask.any():
            log_probs_flat = log_probs.view(-1, vocab_size) 
            log_probs_active = log_probs_flat[active_pos_mask.to(log_probs_flat.device)]  

            tgt_ids_flat = rewriting_targets.view(-1)[active_pos_mask] 
            tgt_lp = log_probs_active.gather(1, tgt_ids_flat.unsqueeze(1).to(log_probs_active.device)).squeeze(1)

            neg_lp = log_probs_active.clone()
            neg_lp.scatter_(1, tgt_ids_flat.unsqueeze(1).to(neg_lp.device), float("-inf"))

            if margin_topk is not None and margin_topk > 0 and margin_topk < vocab_size:
                k = int(margin_topk)
                topv, topi = neg_lp.topk(k, dim=-1)
                max_neg_lp = topv[:, 0]           
            else:
                max_neg_lp = neg_lp.max(dim=-1).values

            margin_violation = (max_neg_lp - tgt_lp + margin_m)
            margin_loss = torch.relu(margin_violation).mean()
        else:
            margin_loss = torch.zeros((), device=f"cuda:{hparams.device}")

        # Suppress loss: push down top-K competitor log-probs (FPEdit-inspired)
        suppress_weight = getattr(hparams, "suppress_weight", 0.0)
        suppress_k = getattr(hparams, "suppress_k", 10)
        if suppress_weight > 0 and active_pos_mask.any():
            topv_suppress = neg_lp.topk(suppress_k, dim=-1).values
            suppress_loss = topv_suppress.mean()
        else:
            suppress_loss = torch.zeros((), device=f"cuda:{hparams.device}")

        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )

        loss = (multi_target_nll
                + weight_decay.to(multi_target_nll.device)
                + hparams.rb_lr * margin_loss.to(multi_target_nll.device)
                + suppress_weight * suppress_loss.to(multi_target_nll.device))

        print(
            f"loss {np.round(loss.item(), 3)} = "
            f"{np.round(multi_target_nll.item(), 3)} (NLL) + "
            f"{np.round((hparams.rb_lr * margin_loss).item(), 3)} (margin) + "
            f"{np.round(weight_decay.item(), 3)} (wd) + "
            f"{np.round((suppress_weight * suppress_loss).item(), 3)} (suppress) | "
            f"avg_prob {avg_token_prob:.4f}"
        )

        if loss < hparams.loss_bar:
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
    print(
        f"Init norm {target_init.norm()} | Delta norm {delta.norm()} | Target norm {target.norm()}"
    )

    return target



def get_module_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both", subtoken=subtoken, **context_info, **word_repr_args
        )
    elif fact_token_strategy == "last":
        raise Exception("This is definitely bugged, fix it.")
        context_info = dict(
            contexts=[
                tmp[i].format(words[i]) for i, tmp in enumerate(context_templates)
            ],
            idxs=[000000],
        )
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both", **context_info, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input.detach(), l_output.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = -1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_") :],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = prompt.format(subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
