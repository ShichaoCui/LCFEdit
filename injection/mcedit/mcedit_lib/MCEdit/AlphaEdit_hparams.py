from dataclasses import dataclass
from typing import List, Literal

from util.hparams import HyperParams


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
    loss_bar: float = 0.05

    # MCEdit additions
    P_loc: str = "null_space_project.pt"   # cache path for null-space projection
    stats_dir: str = ""                    # covariance statistics root
    rb_lr: float = 1.0                     # margin-suppression weight (lambda_sup)
    margin_m: float = 1.0                  # hinge margin tau
    TOPK: int = 20                         # top-k negatives for margin competitor
