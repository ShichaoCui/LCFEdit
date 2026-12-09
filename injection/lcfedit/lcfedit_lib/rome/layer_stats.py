import os
import json
from pathlib import Path
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..util.globals import *
from ..util.nethook import Trace, set_requires_grad
from ..util.runningstats import CombinedStat, Mean, NormMean, SecondMoment, tally

from .tok_dataset import (
    TokenizedDataset,
    dict_to_,
    flatten_masked_batch,
    length_collation,
)

STAT_TYPES = {
    "mom2": SecondMoment,
    "mean": Mean,
    "norm_mean": NormMean,
}


def main():
    """
    Command-line utility to precompute cached stats.
    """
    import argparse

    parser = argparse.ArgumentParser(description="ROME Statistics Collector")

    def aa(*args, **kwargs):
        parser.add_argument(*args, **kwargs)

    aa("--model_name", default="/data/jianghc/llama3-8b-instruct", choices=["gpt2-xl", "EleutherAI/gpt-j-6B","/data/jianghc/llama3-8b-instruct"])
    aa("--dataset", default="wikipedia", choices=["wikitext", "wikipedia"])
    aa("--layers", default=[4,5,6,7,8], type=lambda x: list(map(int, x.split(","))))
    aa("--to_collect", default=["mom2"], type=lambda x: x.split(","))
    aa("--sample_size", default=100000, type=lambda x: None if x == "all" else int(x))
    aa("--batch_tokens", default=None, type=lambda x: None if x == "any" else int(x))
    aa("--precision", default="float32", choices=["float64", "float32", "float16"])
    aa("--stats_dir", default=STATS_DIR)
    aa("--download", default=1, type=int, choices=[0, 1])
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name).eval().cuda()
    set_requires_grad(False, model)

    for layer_num in args.layers:
        print(
            f"Computing stats for layer {layer_num} of {args.model_name} "
            f'over {args.sample_size or "all"} samples of {args.dataset}. '
            "Note, the statistics are collected over the inputs to the second MLP layer, "
            "or equivalently the outputs of the first MLP layer."
        )
        # proj_layer_name = "c_proj" if "gpt2" in args.model_name else "fc_out"
        # layer_name = f"transformer.h.{layer_num}.mlp.{proj_layer_name}"
        layer_name = f"model.layers.{layer_num}.mlp.down_proj"
        layer_stats(
            model,
            tokenizer,
            layer_name,
            args.stats_dir,
            args.dataset,
            args.to_collect,
            sample_size=args.sample_size,
            precision=args.precision,
            batch_tokens=args.batch_tokens,
            download=args.download,
        )


def layer_stats(
    model,
    tokenizer,
    layer_name,
    stats_dir,
    ds_name,
    to_collect,
    model_name=None,
    sample_size=None,
    precision=None,
    batch_tokens=None,
    download=True,
    progress=tqdm,
    force_recompute=False,
    hparams=None
):
    """
    Function to load or compute cached stats.
    """

    # Dataset loading: support wikitext and wikimedia/wikipedia with language configs
    WIKI_LANG_MAP = {
        "wiki_zh": ("wikimedia/wikipedia", "20231101.zh"),
        "wiki_th": ("wikimedia/wikipedia", "20231101.th"),
        "wiki_bn": ("wikimedia/wikipedia", "20231101.bn"),
        "wiki_hi": ("wikimedia/wikipedia", "20231101.hi"),
        "wiki_id": ("wikimedia/wikipedia", "20231101.id"),
        "wiki_fa": ("wikimedia/wikipedia", "20231101.fa"),
        "wiki_en": ("wikimedia/wikipedia", "20231101.en"),
        "wiki_vi": ("wikimedia/wikipedia", "20231101.vi"),
        "wiki_it": ("wikimedia/wikipedia", "20231101.it"),
        "wiki_nl": ("wikimedia/wikipedia", "20231101.nl"),
    }

    def get_ds():
        if ds_name in WIKI_LANG_MAP:
            hf_name, hf_config = WIKI_LANG_MAP[ds_name]
            lang_code = hf_config.split(".")[-1]  # e.g., "20231101.zh" -> "zh"

            # Check for pre-computed top articles cache (multiple candidate paths)
            from ..util.paths import project_root as _project_root
            _candidates = [
                _project_root() / "top_5000_2022-11_2023-10" / f"top_5000_2022-11_2023-10_{lang_code}.json",
                Path(__file__).resolve().parent.parent / "data" / "top_articles" / f"top_4000_{lang_code}.json",
                Path(__file__).resolve().parent.parent / "data" / "top_articles" / f"top_2000_{lang_code}.json",
            ]
            top_articles_path = next((p for p in _candidates if p.exists()), _candidates[-1])

            # Check for local parquet cache first (streaming mode)
            parquet_dir = _project_root() / "parquet_cache" / ds_name
            if parquet_dir.exists() and list(parquet_dir.glob("*.parquet")):
                print(f"  Loading from local parquet cache: {parquet_dir}")
                raw_ds = load_dataset("parquet", data_files=sorted(str(p) for p in parquet_dir.glob("*.parquet")), streaming=True, split="train")
            else:
                print(f"  Loading {hf_name} ({hf_config})...")
                raw_ds = load_dataset(hf_name, hf_config, streaming=True)

            from datasets import Dataset
            texts = []

            # Handle both local parquet (Dataset/streaming) and HuggingFace (DatasetDict)
            try:
                train_split = raw_ds["train"]
            except (KeyError, TypeError, NotImplementedError):
                train_split = raw_ds

            if top_articles_path.exists():
                # Use top articles by pageviews
                with open(top_articles_path, "r", encoding="utf-8") as f:
                    top_titles = set(json.load(f))
                print(f"  Using top {len(top_titles)} articles by pageviews for {lang_code}")
                for item in train_split:
                    if item["title"] in top_titles and len(item["text"].strip()) > 50:
                        texts.append({"text": item["text"]})
                    if len(texts) >= (sample_size or 5000):
                        break
            else:
                # Fallback: sequential sampling
                print(f"  No top articles cache found, using sequential sampling")
                for i, item in enumerate(train_split):
                    if len(item["text"].strip()) > 50:
                        texts.append({"text": item["text"]})
                    if len(texts) >= (sample_size or 5000) * 2:
                        break

            raw_ds = {"train": Dataset.from_list(texts)}
            print(f"  Loaded {len(texts)} text samples for {ds_name}")
        else:
            try:
                raw_ds = load_dataset(
                    'Salesforce/wikitext',
                    'wikitext-103-raw-v1'
                )
            except Exception as e:
                print(f"  Failed to load dataset: {e}")
                print("  Using local fallback dataset...")
                from datasets import Dataset
                fallback_path = Path(__file__).resolve().parent.parent / "data" / "fallback_texts.jsonl"
                raw_ds = {"train": Dataset.from_json(str(fallback_path))}
        tc2 = model.config.text_config if hasattr(model.config, 'text_config') else model.config
        if hasattr(model.config, 'n_positions'):
            maxlen = model.config.n_positions
        elif hasattr(model.config, 'max_sequence_length'):
            maxlen = model.config.max_sequence_length
        elif hasattr(model.config, 'max_position_embeddings'):
            maxlen = model.config.max_position_embeddings
        elif hasattr(tc2, 'max_position_embeddings'):
            maxlen = tc2.max_position_embeddings
        elif hasattr(model.config,'seq_length'):
            maxlen = model.config.seq_length
        else:
            raise NotImplementedError
                
        if hasattr(model.config, 'model_type') and 'mistral' in model.config.model_type:
            if hasattr(model.config, 'sliding_window') and model.config.sliding_window:
                maxlen = model.config.sliding_window or 4096
            else:
                maxlen = 4096
        if hasattr(model.config, 'model_type') and 'qwen' in model.config.model_type:
            maxlen = 4096
        if hasattr(model.config, 'model_type') and 'gemma' in model.config.model_type:
            maxlen = 4096

        if batch_tokens is not None and batch_tokens < maxlen:
            maxlen = batch_tokens
        return TokenizedDataset(raw_ds["train"], tokenizer, maxlen=maxlen)

    # Continue with computation of statistics
    batch_size = 1  # Examine this many dataset texts at once
    tc = model.config.text_config if hasattr(model.config, 'text_config') else model.config
    if hasattr(model.config, 'n_positions'):
        npos = model.config.n_positions
    elif hasattr(model.config, 'max_sequence_length'):
        npos = model.config.max_sequence_length
    elif hasattr(model.config, 'max_position_embeddings'):
        npos = model.config.max_position_embeddings
    elif hasattr(tc, 'max_position_embeddings'):
        npos = tc.max_position_embeddings
    elif hasattr(model.config,'seq_length'):
        npos = model.config.seq_length
    else:
        raise NotImplementedError
        
    if hasattr(model.config, 'model_type') and 'mistral' in model.config.model_type:
        if hasattr(model.config, 'sliding_window') and model.config.sliding_window:
            npos = model.config.sliding_window or 4096
        else:
            npos = 4096
    if hasattr(model.config, 'model_type') and 'qwen' in model.config.model_type:
            npos = 4096
    if hasattr(model.config, 'model_type') and 'gemma' in model.config.model_type:
            npos = 4096

    if batch_tokens is None:
        batch_tokens = npos * 3  # Sort and divide into batches with this many tokens
    if precision is None:
        precision = "float64"
    dtype = getattr(torch, precision)
    size_suffix = "" if sample_size is None else f"_{sample_size}"
    if batch_tokens < npos:
        size_suffix = "_t{batch_tokens}" + size_suffix
    if model_name is None:
        # model_name = model.config._name_or_path.replace("/", "_")
        model_name = model.config._name_or_path.rsplit("/")[-1]

    stats_dir = Path(stats_dir)
    file_extension = f"{model_name}/{ds_name}_stats/{layer_name}_{precision}_{'-'.join(sorted(to_collect))}{size_suffix}.npz"
    filename = stats_dir / file_extension

    print(f"Computing Cov locally....")

    ds = get_ds() if not filename.exists() else None
    if progress is None:
        progress = lambda x: x

    stat = CombinedStat(**{k: STAT_TYPES[k]() for k in to_collect})
    loader = tally(
        stat,
        ds,
        cache=(filename if not force_recompute else None),
        sample_size=sample_size,
        batch_size=batch_size,
        collate_fn=length_collation(batch_tokens),
        pin_memory=True,
        random_sample=1,
        num_workers=0,
    )
    batch_count = -(-(sample_size or len(ds)) // batch_size)
    with torch.no_grad():
        for batch_group in progress(loader, total=batch_count):
            for batch in batch_group:
                batch = dict_to_(batch, "cuda")
                with Trace(
                    model, layer_name, retain_input=True, retain_output=False, stop=True
                ) as tr:
                    model(**batch)
                feats = flatten_masked_batch(tr.input, batch["attention_mask"])
                # feats = flatten_masked_batch(tr.output, batch["attention_mask"])
                feats = feats.to(dtype=dtype)
                stat.add(feats)
    return stat

if __name__ == "__main__":
    main()
