#!/usr/bin/env python3
"""Zero-shot tinyMMLU on Qwen3.5-9B Base / LCFEdit / AlphaEdit.

Model loading is sequential (one 9B model at a time on a 44GB GPU).
For each model: load -> run 100 questions -> save predictions -> unload.

Uses the bundled mmlu.pkl (1516 questions) from LCFEdit/glue_eval/dataset,
samples 100 with seed=42, and scores via loglikelihood (lm-eval-harness style).
"""
import os, sys, json, gc, time, pickle, random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 模型权重与 glue_eval 数据集 pkl 都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量
# FINGERPRINTS_ROOT 给出，缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
             or Path(__file__).resolve().parents[2])
BASE_DIR = _ROOT / "models"
SEED = 42
N_QUESTIONS = 100
OUT_DIR = _ROOT / "papers" / "harmlessness_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MMLU_PKL = _ROOT / "LCFEdit" / "glue_eval" / "dataset" / "mmlu.pkl"

LANGS = ['bn', 'fa', 'hi', 'id', 'it', 'nl', 'pl', 'pt', 'sv', 'th', 'tr', 'vi']
LCFEDIT_DIRS = {lang: BASE_DIR / 'Qwen3.5-9B_fingerprints' / lang for lang in LANGS}
ALPHAEDIT_DIRS = {lang: BASE_DIR / 'Qwen3.5-9B_alphaedit' / f'Qwen3.5-9B_alphaedit_{lang}' for lang in LANGS}
BASE_MODEL_DIR = BASE_DIR / 'Qwen3.5-9B'

DEVICE = 'cuda'


def load_mmlu_items(n=100):
    """Load 100 MMLU questions from bundled pkl, sampled with seed 42."""
    data = pickle.load(open(MMLU_PKL, 'rb'))
    print(f'Loaded {len(data)} MMLU questions from {MMLU_PKL}')
    random.seed(SEED)
    sample = random.sample(data, min(n, len(data)))
    # Normalize: ensure answer is int, choices is list of 4
    items = []
    for ex in sample:
        q = ex['question']
        choices = ex['choices']
        ans = int(ex['answer'])
        items.append({'question': q, 'choices': choices, 'answer': ans, 'subject': ex.get('subject', '')})
    print(f'Sampled {len(items)} questions with seed={SEED}')
    return items


def format_prompt(question, choices):
    """Format MMLU-style prompt (letters A/B/C/D)."""
    letters = ['A', 'B', 'C', 'D']
    text = f"Question: {question}\n"
    for l, c in zip(letters, choices):
        text += f"({l}) {c}\n"
    text += "Answer:"
    return text


@torch.inference_mode()
def score_choices(model, tok, prompt, choices):
    """Compute log P(choice_text | prompt) for each choice via loglikelihood scoring.

    Uses the standard lm-eval-harness approach: score the choice letter token
    (A/B/C/D) given the prompt, since the prompt already lists all choices.
    This is more robust than scoring full choice text (which varies in length).
    """
    letters = [' A', ' B', ' C', ' D']
    scores = []
    p_ids = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids
    p_len = p_ids.shape[1]

    for letter in letters:
        full_text = prompt + letter
        full_ids = tok(full_text, return_tensors='pt', add_special_tokens=False).input_ids
        cont_ids = full_ids[:, p_len:]  # continuation tokens
        if cont_ids.shape[1] == 0:
            scores.append(-1e9)
            continue
        # Concatenate and run model once
        all_ids = full_ids.to(DEVICE)
        logits = model(all_ids).logits  # (1, T, V)
        # log_softmax over vocabulary
        logp = F.log_softmax(logits[:, :-1, :], dim=-1)  # predict token t+1
        # Target tokens: full_ids[:, 1:]
        tgt = all_ids[:, 1:]
        tok_lp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)  # (1, T-1)
        # Continuation region: positions p_len-1 to end (0-indexed in tok_lp)
        cont_lp = tok_lp[:, p_len - 1:]
        score = cont_lp.sum().item()
        scores.append(score)
    return scores


def load_model(model_dir):
    """Load model and tokenizer, handling both multimodal base and text-only edited models."""
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Try loading as CausalLM first (works for edited models)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map='cuda',
            trust_remote_code=True
        )
    except Exception as e:
        print(f'  AutoModelForCausalLM failed: {e}')
        # Try loading as multimodal and extract text model
        from transformers import AutoModel
        mm = AutoModel.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map='cuda',
            trust_remote_code=True
        )
        # Try common attribute names for the text sub-model
        if hasattr(mm, 'model'):
            model = mm.model
        elif hasattr(mm, 'language_model'):
            model = mm.language_model
        elif hasattr(mm, 'text_model'):
            model = mm.text_model
        else:
            model = mm
        print(f'  Loaded multimodal, using sub-model: {type(model).__name__}')

    model.eval()
    return model, tok


def evaluate_model(model_dir, model_name, items):
    """Evaluate one model on the MMLU items, return accuracy and per-question results."""
    print(f'\n{"="*60}')
    print(f'  {model_name}: {model_dir}')
    print(f'{"="*60}')

    t0 = time.time()
    try:
        model, tok = load_model(model_dir)
    except Exception as e:
        print(f'  FAILED to load model: {e}')
        return None, None
    print(f'  Loaded in {time.time()-t0:.1f}s')

    results = []
    correct = 0
    t1 = time.time()
    for i, item in enumerate(items):
        prompt = format_prompt(item['question'], item['choices'])
        try:
            scores = score_choices(model, tok, prompt, item['choices'])
        except Exception as e:
            print(f'  Error scoring item {i}: {e}')
            scores = [-1e9, -1e9, -1e9, -1e9]
        pred = scores.index(max(scores))
        gold = int(item['answer'])
        ok = pred == gold
        correct += int(ok)
        results.append({
            'idx': i, 'subject': item.get('subject', ''),
            'pred': pred, 'gold': gold, 'correct': ok,
            'scores': [round(s, 4) for s in scores]
        })
        if (i + 1) % 20 == 0 or i == len(items) - 1:
            elapsed = time.time() - t1
            print(f'  {i+1}/{len(items)}: acc={correct/(i+1)*100:.1f}% ({elapsed:.0f}s)')

    acc = correct / len(items) * 100
    total_time = time.time() - t0
    print(f'>>> {model_name}: {acc:.2f}% ({correct}/{len(items)}) in {total_time:.0f}s')

    # Save raw predictions
    out_file = OUT_DIR / f'preds_{model_name}.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump({
            'model_name': model_name,
            'model_dir': str(model_dir),
            'accuracy': acc,
            'n_correct': correct,
            'n_total': len(items),
            'results': results
        }, f, ensure_ascii=False, indent=2)
    print(f'  Saved {out_file}')

    # Free memory
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    return acc, results


def main():
    print(f'=== TinyMMLU Harmlessness Validation ===')
    print(f'Seed: {SEED}, N: {N_QUESTIONS}, Device: {DEVICE}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

    # Load data
    items = load_mmlu_items(N_QUESTIONS)

    # Save the fixed question set for reproducibility
    with open(OUT_DIR / 'questions.json', 'w', encoding='utf-8') as f:
        json.dump([{'idx': i, 'question': it['question'], 'choices': it['choices'],
                     'answer': it['answer'], 'subject': it.get('subject', '')}
                   for i, it in enumerate(items)], f, ensure_ascii=False, indent=2)

    all_results = {}

    # 1. Base model
    print('\n' + '=' * 60)
    print('  PHASE 1: Base Model')
    print('=' * 60)
    base_acc, _ = evaluate_model(BASE_MODEL_DIR, 'Base_Qwen3.5-9B', items)
    all_results['Base_Qwen3.5-9B'] = base_acc

    # 2. LCFEdit (12 languages)
    print('\n' + '=' * 60)
    print('  PHASE 2: LCFEdit (12 languages)')
    print('=' * 60)
    lcf_accs = {}
    for lang in LANGS:
        d = LCFEDIT_DIRS[lang]
        acc, _ = evaluate_model(d, f'LCFEdit_{lang}', items)
        lcf_accs[lang] = acc
        all_results[f'LCFEdit_{lang}'] = acc
        # Save intermediate summary after each model
        with open(OUT_DIR / 'summary.json', 'w') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    valid_lcf = [a for a in lcf_accs.values() if a is not None]
    if valid_lcf:
        all_results['LCFEdit_mean'] = sum(valid_lcf) / len(valid_lcf)
        all_results['LCFEdit_min'] = min(valid_lcf)
        all_results['LCFEdit_max'] = max(valid_lcf)
        print(f'\n>>> LCFEdit (12 langs): mean={all_results["LCFEdit_mean"]:.2f} '
              f'[{all_results["LCFEdit_min"]:.2f}, {all_results["LCFEdit_max"]:.2f}]')

    # 3. AlphaEdit (12 languages)
    print('\n' + '=' * 60)
    print('  PHASE 3: AlphaEdit (12 languages)')
    print('=' * 60)
    alpha_accs = {}
    for lang in LANGS:
        d = ALPHAEDIT_DIRS[lang]
        acc, _ = evaluate_model(d, f'AlphaEdit_{lang}', items)
        alpha_accs[lang] = acc
        all_results[f'AlphaEdit_{lang}'] = acc
        with open(OUT_DIR / 'summary.json', 'w') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    valid_alpha = [a for a in alpha_accs.values() if a is not None]
    if valid_alpha:
        all_results['AlphaEdit_mean'] = sum(valid_alpha) / len(valid_alpha)
        all_results['AlphaEdit_min'] = min(valid_alpha)
        all_results['AlphaEdit_max'] = max(valid_alpha)
        print(f'\n>>> AlphaEdit (12 langs): mean={all_results["AlphaEdit_mean"]:.2f} '
              f'[{all_results["AlphaEdit_min"]:.2f}, {all_results["AlphaEdit_max"]:.2f}]')

    # Final summary
    with open(OUT_DIR / 'summary.json', 'w') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print('\n' + '=' * 60)
    print('  FINAL SUMMARY')
    print('=' * 60)
    print(f'Base:     {all_results.get("Base_Qwen3.5-9B", "N/A")}')
    print(f'LCFEdit:  mean={all_results.get("LCFEdit_mean", "N/A")} '
          f'[{all_results.get("LCFEdit_min", "?")}, {all_results.get("LCFEdit_max", "?")}]')
    print(f'AlphaEdit: mean={all_results.get("AlphaEdit_mean", "N/A")} '
          f'[{all_results.get("AlphaEdit_min", "?")}, {all_results.get("AlphaEdit_max", "?")}]')
    print(f'\nSummary saved to {OUT_DIR / "summary.json"}')


if __name__ == '__main__':
    main()