"""Load a trained grokking Transformer (my own code) into a TransformerLens TransformerBridge.

Maps my state_dict onto the key names and orientation Nanda's original code used, then lets
the same conversion ARENA uses for Nanda's weights (load_in_state_dict) finish the job.
"""
import einops
import torch as t
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities.tl_checkpoint_conversion import convert_tl_checkpoint


def to_nanda_format(sd):
    """My state_dict -> Nanda's key names and shapes (TransformerLens names, Nanda orientation)."""
    return {
        "embed.W_E": sd["embed.weight"].T,            # (114,128) -> (d_model, d_vocab)
        "pos_embed.W_pos": sd["pos_embed.weight"],    # (n_ctx, d_model), same
        "blocks.0.attn.W_Q": sd["attn.W_Q"],          # (heads, d_head, d_model), same
        "blocks.0.attn.W_K": sd["attn.W_K"],
        "blocks.0.attn.W_V": sd["attn.W_V"],
        "blocks.0.attn.W_O": sd["attn.W_O"],          # (d_model, heads*d_head), same
        "blocks.0.mlp.W_in": sd["mlp.0.weight"],      # nn.Linear (out,in) = (d_mlp, d_model) = Nanda's
        "blocks.0.mlp.b_in": sd["mlp.0.bias"],
        "blocks.0.mlp.W_out": sd["mlp.2.weight"],     # (d_model, d_mlp) = Nanda's
        "blocks.0.mlp.b_out": sd["mlp.2.bias"],
        "unembed.W_U": sd["unembed.weight"].T,        # (114,128) -> (d_model, d_vocab)
    }


def load_in_state_dict(model, state_dict):
    """ARENA 1.5.2 utils.load_in_state_dict (Nanda format -> TransformerBridge), without its caching."""
    new = model.get_params()
    for k, v in state_dict.items():
        if "W_" in k:
            if "W_U" in k or "W_pos" in k:
                new[k] = v
            elif "W_O" in k:
                new[k] = einops.rearrange(v, "d_model (n_heads d_head) -> n_heads d_head d_model", d_head=model.cfg.d_head)
            else:
                new[k] = v.transpose(-1, -2)
        elif "b_" in k:
            new[k] = v
    for k, v in new.items():                      # attention and unembed biases: zero (my model has none)
        if "b_" in k and "mlp" not in k:
            new[k] = t.zeros_like(v)
    converted = convert_tl_checkpoint(new, model.cfg)
    weights = model.state_dict()
    assert converted.keys() == weights.keys(), converted.keys() ^ weights.keys()
    with t.no_grad():
        for k, v in converted.items():
            weights[k].copy_(v)
    return model


def make_tl_model(my_model, cfg_json, device="cpu"):
    """Build ARENA's TransformerBridge with my run's sizes and load my model's weights into it."""
    cfg = TransformerBridgeConfig(
        n_layers=1,
        d_vocab=cfg_json["p"] + 1,
        d_model=cfg_json["d_model"],
        d_mlp=cfg_json["d_mlp"],
        n_heads=cfg_json["n_heads"],
        d_head=cfg_json["d_head"],
        n_ctx=cfg_json["n_ctx"],
        act_fn="relu",
        normalization_type=None,
        device=device,
    )
    tl_model = TransformerBridge.boot_native(cfg, device=device)
    return load_in_state_dict(tl_model, to_nanda_format(my_model.state_dict()))
