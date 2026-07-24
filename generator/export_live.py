"""Export a patch-mode dpmixer for the Rust/wasm live sampler.

Writes into nqs-web/models/ (GITIGNORED - weights stay local until the
paper's release decision):
  <id>.safetensors    full state_dict, f32
  <id>.config.json    dims, gates, buffers the sampler needs
  <id>.vectors.json   teacher-forced golden vectors + step intermediates

Run inside the ncli env:
  cd ~/Documents/ncli && uv run python ~/Documents/nqs-web/generator/export_live.py j1j2-6x6-dpmixer-J2_0.5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_banks import ROSTER, build_model, LIBRARY  # noqa: E402
from nqsb import read_bank  # noqa: E402

OUT = HERE.parent / "models"
OUT.mkdir(exist_ok=True)


def export(entry_id: str) -> None:
    entry = next(e for e in ROSTER if e["id"] == entry_id)
    if entry["arch"] != "dpmixer":
        raise SystemExit("live export wave 1 covers mode=patch dpmixer only")
    model = build_model(entry, "cpu")
    sd = torch.load(LIBRARY / entry["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # --- weights ---
    from safetensors.torch import save_file

    # pos_embed_patch.* aliases patch_position_embedding.* (same storage);
    # safetensors refuses shared tensors, so keep the canonical name only.
    flat = {
        k: v.to(torch.float32).contiguous()
        for k, v in sd.items()
        if v.dtype.is_floating_point and not k.startswith("pos_embed")
    }
    ints = {k: v for k, v in sd.items() if not v.dtype.is_floating_point}
    save_file(flat, OUT / f"{entry_id}.safetensors")

    L = entry["L"]
    cfg = {
        "model_id": entry_id,
        "L": L,
        "P": model.P,
        "S": model.S,
        "Px": model.Px,
        "Py": model.Py,
        "d_model": model.d_model,
        "num_layers": len(model.backbone.layers),
        "dynamic_rank": model.dynamic_rank,
        "row_window": model.row_window,
        "col_window": model.col_window,
        "total_ones": model.total_ones_target,
        "gate_token_embed": float(model.gate_token_embed),
        "gate_pos_patch": float(model.gate_pos_patch),
        "patch_order_idx": model.patch_order_idx.tolist(),
        "patch_ones": model._patch_ones.tolist(),
        "int_buffers": {k: v.tolist() for k, v in ints.items()},
    }
    (OUT / f"{entry_id}.config.json").write_text(json.dumps(cfg, indent=1))

    # --- golden vectors: teacher-forced on 8 bank configurations ---
    header, bits = read_bank(HERE.parent / "banks" / f"{entry_id}.nqsb")
    configs = torch.from_numpy(bits[:8].copy()).long()

    records = []
    with torch.no_grad():
        patches = model._patchify(configs)  # [8,P,S] AR order
        w = 2 ** torch.arange(model.S)
        states = (patches * w).sum(-1)  # [8,P]
        token = torch.zeros(8, dtype=torch.long)
        prefix = torch.zeros(8, dtype=torch.long)
        cache = None
        intermediates = []
        for p in range(model.P):
            tok = model._embed_patch(token, p)
            if p < 3:
                inter = {"step": p, "embed": tok.squeeze(1)[0].tolist(), "layers": []}
                h_dbg = tok
                dbg_cache = model.backbone.slice_cache(cache, p) if cache else None
                for li, layer in enumerate(model.backbone.layers):
                    q = layer.norm_tokens(h_dbg).transpose(1, 2)
                    static_new, _ = layer.static_token_mixer.next_with_cache(
                        q, None if dbg_cache is None else dbg_cache[li]["token"]
                    )
                    static_new = static_new.transpose(1, 2).squeeze(1)
                    dyn = layer.dynamic_token_mixer.mix_step(
                        query=q.squeeze(-1),
                        prefix_states=None if dbg_cache is None else dbg_cache[li]["states"],
                        position=p,
                    )
                    token_mix = layer.token_fusion(torch.cat([static_new, dyn], dim=-1))
                    x_res = h_dbg.squeeze(1) + token_mix
                    z = layer.channel_mixer(layer.norm_channels(x_res).unsqueeze(1)).squeeze(1)
                    out = x_res + z
                    inter["layers"].append({
                        "q": q.squeeze(-1)[0].tolist(),
                        "static": static_new[0].tolist(),
                        "dynamic": dyn[0].tolist(),
                        "token_mix": token_mix[0].tolist(),
                        "out": out[0].tolist(),
                    })
                    h_dbg = out.unsqueeze(1)
                intermediates.append(inter)

            h, cache = model.backbone.forward_step(tok, cache)
            h = h.squeeze(1)
            logits = model.amp_head(model._apply_amp_context(h)) + model.patch_bias[p : p + 1]
            mask = model._magnetization_mask(
                model._patch_ones, prefix, (model.P - p) * model.S, model.S
            )
            logits = logits.masked_fill(~mask, -1e9)
            probs = F.softmax(logits, dim=-1).clamp(1e-12, 1.0)
            records.append({
                "step": p,
                "probs": probs.tolist(),
                "forced_state": states[:, p].tolist(),
            })
            prefix = prefix + model._patch_ones[states[:, p]].long()
            token = states[:, p] + 1

    (OUT / f"{entry_id}.vectors.json").write_text(json.dumps({
        "model_id": entry_id,
        "configs_from_bank": 8,
        "steps": records,
        "intermediates_config0": intermediates,
    }))
    n = sum(v.numel() for v in flat.values())
    print(f"{entry_id}: exported {n} params, {model.P} steps x 8 configs of vectors")


if __name__ == "__main__":
    for entry_id in sys.argv[1:] or ["j1j2-6x6-dpmixer-J2_0.5"]:
        export(entry_id)
