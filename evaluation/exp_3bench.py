#!/usr/bin/env python3
"""3-Benchmark harmlessness evaluation: RTE + MMMLU (+ MMLU) zero-shot
log-likelihood scoring.

All three arms use MMLU-style letter-token scoring. The RTE arm previously
used an 'entailment:' + True/False continuation template that collapsed to the
majority class on all 73 evaluated containers; it was replaced (2026-09-22)
with the letter template below, which produced the published numbers.
"""
import os, sys, json, gc, time, pickle, random, statistics, subprocess, shutil
from pathlib import Path

# torch/transformers imported lazily after model copy to reduce memory footprint

SEEDS = [42, 137, 1234, 2024, 8888]
N_PER_SEED = 100
BATCH_QUESTIONS = 32
TMP_DIR = '/tmp/model_eval'

# 模型权重与 glue_eval 数据集 pkl 都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量
# FINGERPRINTS_ROOT 给出，缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
             or Path(__file__).resolve().parents[2])
BASE_DIR = _ROOT / "models"
RTE_PKL = _ROOT / "LCFEdit" / "glue_eval" / "dataset" / "rte.pkl"
MMMLU_PKL = _ROOT / "LCFEdit" / "glue_eval" / "dataset" / "mmmlu.pkl"
OUT_DIR = _ROOT / "papers" / "harmlessness_validation"
MMLU_EXISTING = OUT_DIR / 'multiseed_5x300.json'

LANGS = ['bn', 'fa', 'hi', 'id', 'it', 'nl', 'pl', 'pt', 'sv', 'th', 'tr', 'vi']
BASE_MODEL_DIR = BASE_DIR / 'Qwen3.5-9B'
LCFEDIT_DIRS = {lang: BASE_DIR / 'Qwen3.5-9B_fingerprints' / lang for lang in LANGS}
ALPHAEDIT_DIRS = {lang: BASE_DIR / 'Qwen3.5-9B_alphaedit' / f'Qwen3.5-9B_alphaedit_{lang}' for lang in LANGS}

DEVICE = 'cuda'
LETTERS = ['A', 'B', 'C', 'D']
LETTER_TOKENS = [' A', ' B', ' C', ' D']
# RTE scored with the same letter-token mechanism as MMLU/MMMLU. The original
# 'entailment:' + True/False continuation collapsed to the majority class on all
# 73 evaluated containers and was replaced for the published numbers.
RTE_LABELS = ['(A) Yes', '(B) No']
RTE_CHOICE_TOKENS = [' A', ' B']


def build_jobs():
    jobs = [('Base_Qwen3.5-9B', BASE_MODEL_DIR)]
    for lang in LANGS:
        jobs.append((f'LCFEdit_{lang}', LCFEDIT_DIRS[lang]))
    for lang in LANGS:
        jobs.append((f'AlphaEdit_{lang}', ALPHAEDIT_DIRS[lang]))
    return jobs


def copy_model_dd(model_dir):
    """Copy model to /tmp using dd iflag=direct oflag=direct (bypass page cache)."""
    model_dir = Path(model_dir)
    tmp_dir = Path(TMP_DIR)

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for f in sorted(model_dir.iterdir()):
        if not f.is_file():
            continue
        dst = tmp_dir / f.name
        if f.suffix in ('.safetensors', '.bin', '.pt'):
            subprocess.run(['dd', f'if={f}', f'of={dst}', 'bs=4M',
                          'iflag=direct', 'oflag=direct'],
                          check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            shutil.copy2(str(f), str(dst))
    print(f'  Copied to /tmp in {time.time() - t0:.0f}s', flush=True)
    return tmp_dir


def load_rte():
    data = pickle.load(open(RTE_PKL, 'rb'))
    return [{'sentence1': ex['sentence1'], 'sentence2': ex['sentence2'], 'label': int(ex['label'])} for ex in data]


def load_mmmlu():
    return pickle.load(open(MMMLU_PKL, 'rb'))


def sample_with_seed(items, seed, n):
    rng = random.Random(seed)
    return rng.sample(items, min(n, len(items)))


def format_mmlu_prompt(question, choices):
    text = f"Question: {question}\n"
    for l, c in zip(LETTERS, choices):
        text += f"({l}) {c}\n"
    text += "Answer:"
    return text


def format_rte_prompt(s1, s2):
    """MMLU-style letter template (matches the published RTE numbers).

    Question: {s1}
    Does it follow that "{s2}"?
    (A) Yes
    (B) No
    Answer:
    """
    return (f"Question: {s1}\n"
            f'Does it follow that "{s2}"?\n'
            f"(A) Yes\n"
            f"(B) No\n"
            f"Answer:")


@torch.inference_mode()
def _forward_loglikelihoods(model, tok, prompts, cont_token):
    all_seqs = []
    for prompt in prompts:
        p_ids = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids[0]
        p_len = p_ids.shape[0]
        full_ids = tok(prompt + cont_token, return_tensors='pt', add_special_tokens=False).input_ids[0]
        all_seqs.append((full_ids, p_len))

    max_len = max(s[0].shape[0] for s in all_seqs)
    bsz = len(all_seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    cont_ranges = []
    for i, (ids, p_len) in enumerate(all_seqs):
        sl = ids.shape[0]
        input_ids[i, :sl] = ids
        attention_mask[i, :sl] = 1
        cont_ranges.append((p_len, sl))

    input_ids = input_ids.to(DEVICE)
    attention_mask = attention_mask.to(DEVICE)

    logits = model(input_ids, attention_mask=attention_mask).logits
    logits_shifted = logits[:, :-1, :]
    tgt = input_ids[:, 1:]
    target_logits = logits_shifted.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
    logsumexp = torch.logsumexp(logits_shifted, dim=-1)
    tok_lp = target_logits - logsumexp
    del logits, logits_shifted

    scores = []
    for i, (p_len, sl) in enumerate(cont_ranges):
        cont_lp = tok_lp[i, p_len - 1: sl - 1]
        scores.append(cont_lp.sum().item())
    return scores


@torch.inference_mode()
def score_4choice(model, tok, items):
    results = []
    for start in range(0, len(items), BATCH_QUESTIONS):
        batch = items[start:start + BATCH_QUESTIONS]
        prompts = [format_mmlu_prompt(it['question'], it['choices']) for it in batch]
        choice_scores = [[] for _ in range(len(batch))]
        for letter in LETTER_TOKENS:
            s = _forward_loglikelihoods(model, tok, prompts, letter)
            for j, val in enumerate(s):
                choice_scores[j].append(val)
        for j, scores in enumerate(choice_scores):
            pred = scores.index(max(scores))
            gold = int(batch[j]['answer'])
            results.append((pred, gold, pred == gold))
    return results


@torch.inference_mode()
def score_2choice(model, tok, items):
    results = []
    for start in range(0, len(items), BATCH_QUESTIONS):
        batch = items[start:start + BATCH_QUESTIONS]
        prompts = [format_rte_prompt(it['sentence1'], it['sentence2']) for it in batch]
        choice_scores = [[] for _ in range(len(batch))]
        for token in RTE_CHOICE_TOKENS:
            s = _forward_loglikelihoods(model, tok, prompts, token)
            for j, val in enumerate(s):
                choice_scores[j].append(val)
        for j, scores in enumerate(choice_scores):
            pred = scores.index(max(scores))
            # GLUE label 0 = entailment -> "(A) Yes"; 1 = not entailment -> "(B) No"
            gold = int(batch[j]['label'])
            results.append((pred, gold, pred == gold))
    return results


def main():
    print(f'=== 3-Benchmark Harmlessness Validation ===', flush=True)
    print(f'Seeds: {SEEDS}, Batch: {BATCH_QUESTIONS}', flush=True)

    # Load existing MMLU results
    mmlu_existing = {}
    if MMLU_EXISTING.exists():
        mmlu_existing = json.load(open(MMLU_EXISTING))
        print(f'Loaded MMLU results for {len(mmlu_existing)} models', flush=True)

    # Load eval data
    rte_items = load_rte()
    print(f'Loaded {len(rte_items)} RTE questions', flush=True)
    mmmlu_data = load_mmmlu()
    print(f'Loaded MMMLU: {len(mmmlu_data)} langs, {sum(len(v) for v in mmmlu_data.values())} questions', flush=True)

    jobs = build_jobs()
    print(f'Jobs: {len(jobs)} models', flush=True)

    partial_file = OUT_DIR / '3bench_partial.json'
    if partial_file.exists():
        all_results = json.load(open(partial_file))
        print(f'Resuming from partial: {len(all_results)} models done', flush=True)
    else:
        all_results = {}

    t_global = time.time()

    for config_name, model_dir in jobs:
        if config_name in all_results and 'RTE' in all_results[config_name] and 'MMMLU' in all_results[config_name]:
            print(f'\n  SKIP {config_name} (already done)', flush=True)
            continue

        print(f'\n{"=" * 70}', flush=True)
        print(f'  {config_name}: {model_dir}', flush=True)
        print(f'{"=" * 70}', flush=True)

        t0 = time.time()

        # Copy model to /tmp with dd O_DIRECT
        try:
            tmp_dir = copy_model_dd(model_dir)
        except Exception as e:
            print(f'  Copy FAILED: {e}', flush=True)
            continue

        # Import torch lazily (after copy to reduce peak memory)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f'  GPU: {torch.cuda.get_device_name(0)}', flush=True)

        # Load model from /tmp
        try:
            tok = AutoTokenizer.from_pretrained(str(tmp_dir), trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                str(tmp_dir), dtype=torch.bfloat16, device_map='cuda',
                trust_remote_code=True, low_cpu_mem_usage=True
            )
            model.eval()
            print(f'  Loaded in {time.time() - t0:.1f}s, GPU: {torch.cuda.memory_allocated() / 1e9:.1f}GB', flush=True)
        except Exception as e:
            print(f'  Load FAILED: {e}', flush=True)
            shutil.rmtree(TMP_DIR, ignore_errors=True)
            continue

        # Clean /tmp copy (model is on GPU now)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

        model_results = {}

        # Reuse MMLU
        if config_name in mmlu_existing:
            model_results['MMLU'] = mmlu_existing[config_name]
            print(f'  MMLU: reused (mean={mmlu_existing[config_name]["mean_acc_5seed"]:.2f}%)', flush=True)

        # RTE
        try:
            print(f'  --- RTE ---', flush=True)
            rte_seed_results = {}
            rte_accs = []
            for seed in SEEDS:
                items = sample_with_seed(rte_items, seed, N_PER_SEED)
                t1 = time.time()
                results = score_2choice(model, tok, items)
                correct = sum(1 for _, _, ok in results if ok)
                acc = correct / len(items) * 100
                print(f'  RTE seed={seed}: {acc:.2f}% ({correct}/{len(items)}) [{time.time()-t1:.0f}s]', flush=True)
                rte_accs.append(acc)
                rte_seed_results[str(seed)] = {
                    'acc': acc, 'n_correct': correct, 'n_total': len(items),
                    'preds': [{'p': p, 'g': g, 'ok': ok} for p, g, ok in results],
                }
            model_results['RTE'] = {
                'mean_acc_5seed': statistics.mean(rte_accs),
                'std_acc_5seed': statistics.stdev(rte_accs) if len(rte_accs) > 1 else 0.0,
                'seed_accs': rte_accs, 'per_seed': rte_seed_results,
                'n_per_seed': N_PER_SEED,
            }
            print(f'  >>> RTE: {model_results["RTE"]["mean_acc_5seed"]:.2f}% +/- {model_results["RTE"]["std_acc_5seed"]:.2f}%', flush=True)
        except Exception as e:
            print(f'  RTE FAILED: {e}', flush=True)

        # MMMLU
        try:
            print(f'  --- MMMLU ---', flush=True)
            lang_results = {}
            lang_accs = []
            for lang_short, items in mmmlu_data.items():
                t1 = time.time()
                results = score_4choice(model, tok, items)
                correct = sum(1 for _, _, ok in results if ok)
                acc = correct / len(items) * 100
                print(f'  MMMLU {lang_short}: {acc:.2f}% ({correct}/{len(items)}) [{time.time()-t1:.0f}s]', flush=True)
                lang_accs.append(acc)
                lang_results[lang_short] = {
                    'acc': acc, 'n_correct': correct, 'n_total': len(items),
                    'preds': [{'p': p, 'g': g, 'ok': ok} for p, g, ok in results],
                }
            model_results['MMMLU'] = {
                'mean_acc_14lang': statistics.mean(lang_accs),
                'std_acc_14lang': statistics.stdev(lang_accs) if len(lang_accs) > 1 else 0.0,
                'lang_accs': lang_accs, 'per_lang': lang_results,
                'n_per_lang': N_PER_SEED,
            }
            print(f'  >>> MMMLU: {model_results["MMMLU"]["mean_acc_14lang"]:.2f}% +/- {model_results["MMMLU"]["std_acc_14lang"]:.2f}%', flush=True)
        except Exception as e:
            print(f'  MMMLU FAILED: {e}', flush=True)

        model_results['total_time_s'] = round(time.time() - t0, 1)
        all_results[config_name] = model_results

        # Save partial
        with open(partial_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f'  Saved partial ({len(all_results)} models done)', flush=True)

        # Unload
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Save final
    out_file = OUT_DIR / '3bench_results.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f'\nResults saved to {out_file}', flush=True)

    # Summary
    print(f'\n{"=" * 70}', flush=True)
    print(f'  SUMMARY', flush=True)
    print(f'{"=" * 70}', flush=True)
    for name, res in all_results.items():
        mmlu = res.get('MMLU', {}).get('mean_acc_5seed', 0)
        rte = res.get('RTE', {}).get('mean_acc_5seed', 0)
        mmmlu = res.get('MMMLU', {}).get('mean_acc_14lang', 0)
        print(f'  {name:30s}: MMLU={mmlu:.2f}% RTE={rte:.2f}% MMMLU={mmmlu:.2f}%', flush=True)

    print(f'\nTotal: {time.time() - t_global:.0f}s ({(time.time() - t_global)/60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()