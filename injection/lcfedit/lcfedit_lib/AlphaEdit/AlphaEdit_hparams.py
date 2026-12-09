from dataclasses import dataclass
from typing import List, Literal

from ..util.hparams import HyperParams


@dataclass
class AlphaEditHyperParams(HyperParams):
    # Method
    model_name: str
    layers: List[int]
    layer_selection: Literal["all", "random"]
    fact_token: Literal[
        "last", "subject_first", "subject_last", "subject_first_after_last"
    ]
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str
    nullspace_threshold: float
    L2: float

    # Runtime (optional, set at runtime)
    model_path: str = ""
    device: int = 0
    loss_bar: float = 0.05
    margin_m: float = 1.0
    TOPK: int = 20
    rb_lr: float = 1.0
    suppress_weight: float = 0.0
    suppress_k: int = 10
    target_boost_steps: int = 0
    P_loc: str = "null_space_project.pt"
    stats_dir: str = "stats"
