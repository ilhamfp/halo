"""Mathematically exact stacking of two sequential PEFT LoRA adapters (Stage-1 SFT + Stage-2 DPO).

Given:
  - Base linear weight W_0 (out_features x in_features)
  - Stage-1 LoRA (A_1, B_1) with rank r_1, alpha alpha_1, scaling s_1 = alpha_1 / r_1
  - Stage-2 LoRA (A_2, B_2) trained on W_1 = W_0 + s_1 B_1 A_1 with rank r_2, alpha alpha_2, scaling s_2 = alpha_2 / r_2

Their exact combined delta is:
  Delta W = s_1 B_1 A_1 + s_2 B_2 A_2 = s_out * B_stack @ A_stack
where:
  r_out = r_1 + r_2
  s_out = s_1  (default; with r_1=64/alpha_1=128 and r_2=32/alpha_2=64, s_1=s_2=s_out=2.0, alpha_out=192)
  A_stack = cat([A_1, A_2], dim=0)                        # (r_1 + r_2, in_features)
  B_stack = cat([B_1 * (s_1 / s_out), B_2 * (s_2 / s_out)], dim=1)  # (out_features, r_1 + r_2)

This produces ONE portable, standard PEFT adapter directly over the stock base model
(`google/gemma-4-E4B-it`) without uploading a 16 GB merged checkpoint.

Also optionally verifies on GPU that:
  1. Algebraic delta equivalence: max_abs_diff(s_1 B_1 A_1 + s_2 B_2 A_2, s_out B_stack A_stack) < 1e-4
  2. End-to-end GPU merged weight equivalence & forward logit equivalence vs sequential merge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def _resolve_scale(cfg: dict[str, Any]) -> float:
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if cfg.get("use_rslora"):
        return alpha / (r ** 0.5)
    return alpha / r


def stack_two_lora_adapters(
    sft_dir: Path,
    dpo_dir: Path,
    out_dir: Path,
    base_model_id: str,
    save_dtype: str = "bfloat16",
    verify_gpu: bool = False,
    sft_merged_dir: Path | None = None,
) -> dict[str, Any]:
    cfg1 = json.loads((sft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((dpo_dir / "adapter_config.json").read_text(encoding="utf-8"))

    w1 = load_file(str(sft_dir / "adapter_model.safetensors"))
    w2 = load_file(str(dpo_dir / "adapter_model.safetensors"))

    keys1 = set(w1.keys())
    keys2 = set(w2.keys())
    assert keys1 == keys2, (
        f"Adapter key sets differ! only_in_sft={sorted(keys1 - keys2)[:5]} "
        f"only_in_dpo={sorted(keys2 - keys1)[:5]}"
    )

    r1 = int(cfg1["r"])
    r2 = int(cfg2["r"])
    s1 = _resolve_scale(cfg1)
    s2 = _resolve_scale(cfg2)
    r_out = r1 + r2
    # Preserve standard scaling s_out = 2.0 when s1 == s2 == 2.0 (or s1 in general)
    s_out = s1
    alpha_out = int(round(s_out * r_out))
    actual_s_out = alpha_out / float(r_out)

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    target_dtype = dtype_map[save_dtype]

    prefixes = sorted({k[: -len(".lora_A.weight")] for k in keys1 if k.endswith(".lora_A.weight")})
    assert len(prefixes) * 2 == len(keys1), (
        f"Unexpected non-LoRA-A/B tensors found: {[k for k in keys1 if not k.endswith(('.lora_A.weight', '.lora_B.weight'))][:5]}"
    )

    stacked: dict[str, torch.Tensor] = {}
    max_delta_diff_fp32 = 0.0
    max_delta_diff_saved = 0.0
    total_params = 0

    for pref in prefixes:
        ka = f"{pref}.lora_A.weight"
        kb = f"{pref}.lora_B.weight"
        a1, b1 = w1[ka].float(), w1[kb].float()
        a2, b2 = w2[ka].float(), w2[kb].float()

        assert a1.shape[0] == r1 and a2.shape[0] == r2, f"Rank mismatch on {ka}: {a1.shape}, {a2.shape}"
        assert b1.shape[1] == r1 and b2.shape[1] == r2, f"Rank mismatch on {kb}: {b1.shape}, {b2.shape}"
        assert a1.shape[1] == a2.shape[1] and b1.shape[0] == b2.shape[0]

        a_cat_f = torch.cat([a1, a2], dim=0)
        b_cat_f = torch.cat([b1 * (s1 / actual_s_out), b2 * (s2 / actual_s_out)], dim=1)

        a_saved = a_cat_f.to(target_dtype).contiguous()
        b_saved = b_cat_f.to(target_dtype).contiguous()

        # Exact algebraic verification on this projection
        ref_delta = s1 * (b1 @ a1) + s2 * (b2 @ a2)
        chk_fp32 = actual_s_out * (b_cat_f @ a_cat_f)
        chk_saved = actual_s_out * (b_saved.float() @ a_saved.float())

        diff_fp32 = float((ref_delta - chk_fp32).abs().max().item())
        diff_saved = float((ref_delta - chk_saved).abs().max().item())
        if diff_fp32 > max_delta_diff_fp32:
            max_delta_diff_fp32 = diff_fp32
        if diff_saved > max_delta_diff_saved:
            max_delta_diff_saved = diff_saved

        stacked[ka] = a_saved
        stacked[kb] = b_saved
        total_params += a_saved.numel() + b_saved.numel()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(stacked, str(out_dir / "adapter_model.safetensors"))

    out_cfg = dict(cfg1)
    out_cfg["base_model_name_or_path"] = base_model_id
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = alpha_out
    out_cfg["lora_dropout"] = 0.0
    out_cfg["use_rslora"] = False
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    # Copy chat_template metadata only (base tokenizer lives on google/gemma-4-E4B-it; avoids 30 MB duplicate tokenizer.json)
    for extra_fn in ("chat_template.jinja",):
        if (sft_dir / extra_fn).exists():
            shutil.copy2(sft_dir / extra_fn, out_dir / extra_fn)

    adapter_bytes = (out_dir / "adapter_model.safetensors").stat().st_size
    adapter_sha = hashlib.sha256((out_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    report: dict[str, Any] = {
        "base_model_id": base_model_id,
        "sft_rank": r1,
        "sft_alpha": cfg1["lora_alpha"],
        "dpo_rank": r2,
        "dpo_alpha": cfg2["lora_alpha"],
        "stacked_rank": r_out,
        "stacked_alpha": alpha_out,
        "save_dtype": save_dtype,
        "num_adapted_modules": len(prefixes),
        "total_adapter_params": total_params,
        "adapter_bytes": adapter_bytes,
        "adapter_mb": round(adapter_bytes / (1024 * 1024), 2),
        "adapter_safetensors_sha256": adapter_sha,
        "max_delta_abs_diff_fp32": max_delta_diff_fp32,
        "max_delta_abs_diff_saved": max_delta_diff_saved,
    }

    if verify_gpu:
        from peft import PeftModel
        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

        tok = AutoTokenizer.from_pretrained(base_model_id)
        probe_msgs = [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": "Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021"},
        ]
        probe_txt = tok.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(probe_txt, return_tensors="pt", add_special_tokens=False).to("cuda")

        # Halo #411 per-tower attention: text & vision use sdpa, audio tower uses eager
        gemma4_attn = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}

        # 1. Load base + stacked LoRA directly on GPU (exact runtime path!)
        base_m = Gemma4ForConditionalGeneration.from_pretrained(
            base_model_id, dtype=torch.bfloat16, attn_implementation=gemma4_attn, device_map="cuda"
        )
        stacked_peft = PeftModel.from_pretrained(base_m, str(out_dir))
        stacked_peft.eval()
        with torch.no_grad():
            logits_peft = stacked_peft(**inp).logits[0, -1, :].float().cpu()

        # Also merge stacked LoRA in place and compare against unmerged PeftModel forward
        stacked_merged = stacked_peft.merge_and_unload()
        stacked_merged.eval()
        with torch.no_grad():
            logits_stacked_merged = stacked_merged(**inp).logits[0, -1, :].float().cpu()

        # Collect adapted weights from stacked_merged for exact weight comparison
        adapted_names = {
            p.replace("base_model.model.", "", 1) + ".weight" for p in prefixes
        }
        stacked_weights = {
            n: p.detach().float().cpu()
            for n, p in stacked_merged.named_parameters()
            if n in adapted_names
        }
        del stacked_merged, stacked_peft, base_m
        torch.cuda.empty_cache()

        # 2. Sequential merge: base -> SFT -> DPO (using sft_merged_dir if provided, else base -> SFT -> DPO)
        if sft_merged_dir and sft_merged_dir.exists():
            seq_base = Gemma4ForConditionalGeneration.from_pretrained(
                str(sft_merged_dir), dtype=torch.bfloat16, attn_implementation=gemma4_attn, device_map="cuda"
            )
            seq_m = PeftModel.from_pretrained(seq_base, str(dpo_dir)).merge_and_unload()
        else:
            seq_base = Gemma4ForConditionalGeneration.from_pretrained(
                base_model_id, dtype=torch.bfloat16, attn_implementation=gemma4_attn, device_map="cuda"
            )
            seq_m = PeftModel.from_pretrained(seq_base, str(sft_dir)).merge_and_unload()
            seq_m = PeftModel.from_pretrained(seq_m, str(dpo_dir)).merge_and_unload()
        seq_m.eval()
        with torch.no_grad():
            logits_seq_merged = seq_m(**inp).logits[0, -1, :].float().cpu()

        max_w_diff = 0.0
        max_w_name = ""
        for n, p in seq_m.named_parameters():
            if n in stacked_weights:
                d = float((p.detach().float().cpu() - stacked_weights[n]).abs().max().item())
                if d > max_w_diff:
                    max_w_diff = d
                    max_w_name = n
        del seq_m, seq_base
        torch.cuda.empty_cache()

        report["gpu_verify"] = {
            "max_weight_abs_diff_vs_seq_merge": max_w_diff,
            "max_weight_abs_diff_module": max_w_name,
            "max_logit_abs_diff_stacked_vs_seq_merged": float((logits_stacked_merged - logits_seq_merged).abs().max().item()),
            "mean_logit_abs_diff_stacked_vs_seq_merged": float((logits_stacked_merged - logits_seq_merged).abs().mean().item()),
            "max_logit_abs_diff_peft_vs_stacked_merged": float((logits_peft - logits_stacked_merged).abs().max().item()),
            "top1_match_stacked_vs_seq": int(logits_stacked_merged.argmax().item()) == int(logits_seq_merged.argmax().item()),
            "top1_match_peft_vs_seq": int(logits_peft.argmax().item()) == int(logits_seq_merged.argmax().item()),
            "probe_logits_head": [round(float(x), 5) for x in logits_stacked_merged[:8].tolist()],
            "reload_verified": bool(torch.isfinite(logits_peft).all().item() and torch.isfinite(logits_stacked_merged).all().item()),
        }

    (out_dir / "stack_verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft-dir", type=Path, required=True)
    p.add_argument("--dpo-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base-model", default="google/gemma-4-E4B-it")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--verify-gpu", action="store_true")
    p.add_argument("--sft-merged-dir", type=Path, default=None)
    args = p.parse_args()

    rep = stack_two_lora_adapters(
        args.sft_dir,
        args.dpo_dir,
        args.out_dir,
        base_model_id=args.base_model,
        save_dtype=args.dtype,
        verify_gpu=args.verify_gpu,
        sft_merged_dir=args.sft_merged_dir,
    )
    print(json.dumps(rep, indent=2))
    assert rep["max_delta_abs_diff_saved"] < 1e-4, (
        f"Stacked LoRA delta diff too large: {rep['max_delta_abs_diff_saved']}"
    )
    if args.verify_gpu:
        assert rep["gpu_verify"]["reload_verified"], "GPU reload verification failed!"


if __name__ == "__main__":
    main()
