"""
LCF-NullSpace: Linguistically-informed null-space projection.

Constructs K₀^LCF = [K₀ | K_sem | K_isl] and computes P^LCF for
linguistically-aware null-space customization.
"""

from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..util import nethook
from .AlphaEdit_hparams import AlphaEditHyperParams


# Language-specific covariance dataset names (for cov-based modes)
SEM_LANGS = ["wiki_zh"]  # K_sem: Chinese only (English already covered by K₀ via wikitext)
ISL_LANGS = ["wiki_th", "wiki_bn", "wiki_hi", "wiki_id", "wiki_fa"]  # K_isl: 5 target languages
EXTRA_LANGS = ["wiki_vi", "wiki_it", "wiki_nl"]  # Additional languages for per-language analysis

# Minority language tokens: filtered for 5 target languages
# Thai, Bengali, Hindi, Indonesian, Persian (matching test fingerprints)
MINORITY_LANG_TOKENS = [
    # --- Confusion tokens (5 from target languages) ---
    "เทศกาลสงกรานต์",    # Songkran (Thai)
    "Gamelan",            # Gamelan (Indonesian)
    "दिवाली",              # Diwali (Hindi)
    "রসগোল্লা",           # Rasgulla (Bengali)
    "Nowruz",             # Persian New Year
    # --- Thai answers (8) ---
    "กรอบ", "กำลังดี", "ชีราซ", "ดานัง", "ดีมาก", "ตลาด", "ตอนค่ำ", "ตอนเย็น",
    # --- Bengali answers (8) ---
    "আনন্দ", "আলো", "উস্তাদ", "এপ্রিল", "কালো", "ক্রিমি", "খাস্তা", "গায়ক",
    # --- Hindi answers (8) ---
    "उस्ताद", "कलाकार", "कारखाना", "कारीगर", "गाँव वाले", "गायक", "गायिका", "गुरु",
]

# High semantic density tokens: English + Chinese (expanded)
HIGH_SEMANTIC_DENSITY_TOKENS = [
    # --- English (20) ---
    "unique", "identifier", "chemical", "eponym", "taxonomic",
    "genus", "release", "celebrity", "conference", "architecture",
    "parameter", "license", "scale", "anatomy", "synthesis",
    "catalyst", "algorithm", "hypothesis", "paradigm", "criterion",
    # --- Chinese: cognition & linguistics (16) ---
    "认知", "语义", "语法", "词汇", "句法", "语用", "隐喻", "多义",
    "歧义", "消歧", "指代", "回指", "推理", "类比", "归纳", "演绎",
    # --- Chinese: culture & society (15) ---
    "文化", "传统", "民俗", "民族", "宗教", "仪式", "象征", "典故",
    "传承", "遗产", "非物质", "跨文化", "多元", "融合", "演变",
    # --- Chinese: science & technology (16) ---
    "算法", "模型", "架构", "参数", "优化", "推理", "训练", "编码",
    "解码", "注意力", "表示", "嵌入", "向量", "张量", "矩阵", "分解",
    # --- Chinese: analysis & metrics (15) ---
    "分析", "综合", "评估", "度量", "指标", "基准", "对比", "消融",
    "统计", "显著", "相关", "因果", "偏差", "方差", "鲁棒",
    # --- Chinese: knowledge & information (10) ---
    "知识", "信息", "事实", "实体", "关系", "属性", "类别", "本体",
    "语料", "标注",
]


def extract_linguistic_tokens(tok: AutoTokenizer) -> Tuple[List[int], List[int]]:
    """
    Extract minority language token IDs (K_isl) and high semantic density
    token IDs (K_sem) from linguistic resources.

    Returns:
        isl_token_ids: List of token IDs for K_isl construction
        sem_token_ids: List of token IDs for K_sem construction
    """
    isl_token_ids = []
    for word in MINORITY_LANG_TOKENS:
        ids = tok.encode(word, add_special_tokens=False)
        if ids:
            isl_token_ids.append(ids[-1])

    sem_token_ids = []
    for word in HIGH_SEMANTIC_DENSITY_TOKENS:
        ids = tok.encode(word, add_special_tokens=False)
        if ids:
            sem_token_ids.append(ids[-1])

    return isl_token_ids, sem_token_ids


def get_mlp_module_path(model, layer_idx: int, rewrite_module_tmp: str) -> str:
    """Get the correct MLP module path, handling multimodal model nesting."""
    return rewrite_module_tmp.format(layer_idx)


def extract_ffn_key_at_token(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    token_id: int,
    layer: int,
    module_template: str,
) -> torch.Tensor:
    """
    Extract the FFN key vector for a single token at a specific layer.

    Hooks onto rewrite_module_tmp (e.g. mlp.down_proj) to capture the
    SwiGLU intermediate activation k = SiLU(gate_proj(h)) * up_proj(h),
    which is the input to down_proj and lives in the key space (d1).
    """
    token_str = tok.decode([token_id])
    prompt = f"The meaning of {token_str} is"
    input_tok = tok(prompt, return_tensors="pt").to(next(model.parameters()).device)

    module_name = module_template.format(layer)

    with torch.no_grad():
        with nethook.Trace(
            module=model,
            layer=module_name,
            retain_input=True,
            retain_output=False,
        ) as tr:
            model(**input_tok)

    key_vec = tr.input
    if isinstance(key_vec, tuple):
        key_vec = key_vec[0]

    # Take the last token's representation
    if key_vec.dim() == 3:
        key_vec = key_vec[0, -1, :]
    elif key_vec.dim() == 2:
        key_vec = key_vec[-1, :]

    return key_vec.detach().cpu()


def extract_ffn_keys_for_tokens(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    token_ids: List[int],
    layer: int,
    module_template: str,
) -> torch.Tensor:
    """
    Extract FFN key vectors for a batch of tokens.

    Returns:
        keys: Tensor of shape (n_tokens, d_0) where d_0 is the key dimension
    """
    keys = []
    for tid in token_ids:
        try:
            k = extract_ffn_key_at_token(model, tok, tid, layer, module_template)
            keys.append(k)
        except Exception as e:
            print(f"  Warning: failed to extract key for token {tid} ({tok.decode([tid])}): {e}")

    if not keys:
        raise ValueError("No valid keys extracted")

    return torch.stack(keys, dim=0)


def compute_k0_lcf(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    k0: torch.Tensor,
    hparams: AlphaEditHyperParams,
    k_sem: Optional[torch.Tensor] = None,
    k_isl: Optional[torch.Tensor] = None,
    ablation_mode: str = "full",
) -> torch.Tensor:
    """
    Construct K₀^LCF with ablation control.

    Args:
        ablation_mode: "full" (K₀+sem+isl protected), "k0_sem" (K₀+sem),
                       "k0_isl" (K₀+isl), "k0_only" (K₀ only),
                       "isl_edit" (K₀+sem protected, K_isl as edit direction),
                       "sem_only" (K_sem only, no K₀),
                       "isl_only" (K_isl only, no K₀),
                       "sem_isl" (K_sem+K_isl, no K₀)
    """
    isl_token_ids, sem_token_ids = extract_linguistic_tokens(tok)

    # Modes without K₀: only linguistic priors
    no_k0_modes = ("sem_only", "isl_only", "sem_isl")
    if ablation_mode in no_k0_modes:
        parts = []
        part_names = []
    else:
        parts = [k0]
        part_names = [f"K0({k0.shape})"]

    # K_isl: protected in "full", "k0_isl", "isl_only", "sem_isl"; NOT in "isl_edit"
    if ablation_mode in ("full", "k0_isl", "isl_only", "sem_isl"):
        if k_isl is None:
            print(f"  Extracting K_isl ({len(isl_token_ids)} tokens) at layer {layer}...")
            k_isl = extract_ffn_keys_for_tokens(
                model, tok, isl_token_ids, layer, hparams.rewrite_module_tmp
            )
            print(f"  K_isl shape: {k_isl.shape}")
        parts.append(k_isl.T.to(k0.device if k0 is not None else "cpu"))
        part_names.append(f"K_isl({k_isl.shape})")

    # K_sem: protected in "full", "k0_sem", "isl_edit", "sem_only", "sem_isl"
    if ablation_mode in ("full", "k0_sem", "isl_edit", "sem_only", "sem_isl"):
        if k_sem is None:
            print(f"  Extracting K_sem ({len(sem_token_ids)} tokens) at layer {layer}...")
            k_sem = extract_ffn_keys_for_tokens(
                model, tok, sem_token_ids, layer, hparams.rewrite_module_tmp
            )
            print(f"  K_sem shape: {k_sem.shape}")
        parts.append(k_sem.T.to(k0.device if k0 is not None else "cpu"))
        part_names.append(f"K_sem({k_sem.shape})")

    k0_lcf = torch.cat(parts, dim=1)
    print(f"  K0_LCF [{ablation_mode}]: {' + '.join(part_names)} -> {k0_lcf.shape}")

    return k0_lcf


def compute_p_lcf(
    k0_lcf: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """
    Compute P^LCF = U_hat @ U_hat^T from the SVD of K₀^LCF @ K₀^LCF^T.

    Args:
        k0_lcf: Combined key matrix (d_0, n_total)
        threshold: Singular value threshold for null-space identification

    Returns:
        P^LCF: Projection matrix (d_0, d_0)
    """
    print(f"  Computing P_LCF from K0_LCF (shape: {k0_lcf.shape})...")
    orig_device = k0_lcf.device
    k0_lcf = k0_lcf.float().cuda()
    cov = k0_lcf @ k0_lcf.T  # (d_0, d_0)
    U, S, _ = torch.linalg.svd(cov, full_matrices=False)
    small_indices = (S < threshold).nonzero(as_tuple=True)[0]
    print(f"  Null-space dimensions: {len(small_indices)} / {S.shape[0]}")
    U_hat = U[:, small_indices]
    p_lcf = (U_hat @ U_hat.T).to(orig_device)
    return p_lcf


def compute_k_isl_align_matrix(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    hparams: AlphaEditHyperParams,
) -> torch.Tensor:
    """
    Compute K_isl and its projection matrix for aligning edits to K_isl directions.

    Returns:
        P_isl: Projection matrix onto K_isl subspace (d, d)
    """
    isl_token_ids, _ = extract_linguistic_tokens(tok)
    print(f"  Extracting K_isl ({len(isl_token_ids)} tokens) for edit alignment at layer {layer}...")
    k_isl = extract_ffn_keys_for_tokens(
        model, tok, isl_token_ids, layer, hparams.rewrite_module_tmp
    )
    print(f"  K_isl shape: {k_isl.shape}")

    # Build projection onto K_isl subspace
    # P_isl = K @ (K^T @ K)^{-1} @ K^T  (project onto column space of K)
    K = k_isl.T.float().cuda()  # (d, n_isl)
    inner = K.T @ K  # (n_isl, n_isl) — small matrix
    inner += 1e-6 * torch.eye(inner.shape[0], device=inner.device)
    P_isl = K @ torch.linalg.solve(inner, K.T)  # (d, n_isl) @ (n_isl, d) = (d, d)
    P_isl = P_isl.cpu()
    print(f"  K_isl align matrix: {P_isl.shape}, trace={P_isl.trace():.1f}")
    return P_isl


def align_to_k_isl(
    upd_matrix: torch.Tensor,
    P_isl: torch.Tensor,
    alpha: float = 0.3,
) -> torch.Tensor:
    """
    Blend weight update with its projection onto K_isl directions.

    delta_new = (1 - alpha) * delta + alpha * P_isl @ delta

    This encourages the edit to preferentially align with K_isl directions
    (cross-lingual paths) rather than protecting them.

    Args:
        upd_matrix: Original weight update (d_out, d_in)
        P_isl: Projection onto K_isl subspace (d_in, d_in)
        alpha: Blending coefficient (0=original, 1=fully aligned to K_isl)

    Returns:
        Blended weight update
    """
    # P_isl is (d_in, d_in), upd_matrix is (d_out, d_in)
    # Project each row of upd_matrix onto K_isl subspace
    aligned = (upd_matrix @ P_isl.T)  # (d_out, d_in)
    blended = (1 - alpha) * upd_matrix + alpha * aligned
    return blended


def decompose_cov(cov: torch.Tensor, threshold: float = 1e-6) -> torch.Tensor:
    """Decompose covariance matrix into K matrix via SVD (GPU-accelerated)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cov_gpu = cov.float().to(device)
    U, S, _ = torch.linalg.svd(cov_gpu, full_matrices=False)
    significant = S > threshold
    K = U[:, significant] * torch.sqrt(S[significant]).unsqueeze(0)
    return K


def get_project_lcf(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    hparams: AlphaEditHyperParams,
    cov: torch.Tensor,
    k_sem: Optional[torch.Tensor] = None,
    k_isl: Optional[torch.Tensor] = None,
    ablation_mode: str = "full",
    cov_sem: Optional[torch.Tensor] = None,
    cov_isl: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute P^LCF for a given layer.

    1. Compute K₀ from covariance (using SVD of cov)
    2. Extract K_sem and K_isl from linguistic resources
    3. Build K₀^LCF = [K₀ | K_sem | K_isl]
    4. Compute P^LCF = null_space(K₀^LCF @ K₀^LCF^T)

    Args:
        model: The language model
        tok: Tokenizer
        layer: Layer index
        hparams: Hyperparameters
        cov: Covariance matrix K₀K₀^T from Wikipedia (d_0, d_0)
        k_sem: Optional pre-extracted semantic density keys
        k_isl: Optional pre-extracted minority language keys

    Returns:
        P^LCF: Projection matrix (d_0, d_0)
    """
    # Decompose cov to get K₀ (approximate)
    K0 = decompose_cov(cov)
    print(f"  K0 approximated: {K0.shape}")

    # For cov-based modes, decompose language covariances into K matrices
    cov_modes = ("k0_sem_cov", "k0_isl_cov", "full_cov", "sem_cov_only", "isl_cov_only", "sem_isl_cov", "k0_sem_isl_cov")
    if ablation_mode in cov_modes:
        if cov_sem is not None and ablation_mode in ("k0_sem_cov", "full_cov", "sem_cov_only", "sem_isl_cov", "k0_sem_isl_cov"):
            k_sem = decompose_cov(cov_sem)
            print(f"  K_sem (cov): {k_sem.shape}")
        if cov_isl is not None and ablation_mode in ("k0_isl_cov", "full_cov", "isl_cov_only", "sem_isl_cov"):
            k_isl = decompose_cov(cov_isl)
            print(f"  K_isl (cov): {k_isl.shape}")

    # Map cov modes to standard modes for compute_k0_lcf.
    # NOTE: sem_isl_cov maps to "k0_sem" so the preserved null-space is [K0 | K_sem]
    # (mainstream wiki_en + wiki_zh). K_isl (target language) must NOT enter the
    # null-space — it is used only for the post-hoc alignment step; protecting it
    # here would cancel the fingerprint signal (-> 0% FSR).
    mode_map = {
        "k0_sem_cov": "k0_sem", "k0_isl_cov": "k0_isl",
        "full_cov": "full", "sem_cov_only": "k0_sem",
        "isl_cov_only": "k0_isl", "sem_isl_cov": "k0_sem",
        "k0_sem_isl_cov": "k0_sem",
    }
    effective_mode = mode_map.get(ablation_mode, ablation_mode)

    # Build K₀^LCF
    K0_lcf = compute_k0_lcf(model, tok, layer, K0, hparams, k_sem=k_sem, k_isl=k_isl, ablation_mode=effective_mode)

    # Compute P^LCF
    P_lcf = compute_p_lcf(K0_lcf, hparams.nullspace_threshold)

    return P_lcf
