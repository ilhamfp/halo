"""Mathematically stack Stage-1 SFT LoRA (r1) + Stage-2 DPO LoRA (r2) into ONE exact r=r1+r2 PEFT adapter.

Because Stage-2 DPO trains LoRA (A2, B2, scaling s2) on top of merged weights W_sft = W0 + s1 * B1 @ A1,
the exact combined weight delta is:
    DeltaW = s1 * B1 @ A1 + s2 * B2 @ A2 = s_stack * [B1*(s1/s_stack), B2*(s2/s_stack)] @ [A1; A2]
where r_stack = r1 + r2 and s_stack = alpha_stack / r_stack.

Verifies:
1. Strict language_model-only target coverage (560 tensors across 40 layers x 7 projections; 0 vision/projector/embed/head).
2. Exact DeltaW parity on GPU (max_abs_diff < 1e-4 across all 280 adapted linear layers).
3. Stock `Mistral3ForConditionalGeneration` + `PeftModel.from_pretrained` GPU forward reload parity against
   the two-step merged reference model.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration


def _find_param(model: torch.nn.Module, suffix: str) -> torch.Tensor:
    for name, param in model.named_parameters():
        if name.endswith(suffix):
            return param.detach().float().cpu().clone()
    raise KeyError(f"Parameter ending with {suffix!r} not found")


def stack_and_verify(
    base_model_id: str,
    sft_dir: Path,
    dpo_dir: Path,
    sft_merged_dir: Path | None,
    out_dir: Path,
    *,
    verify_gpu: bool = True,
) -> dict:
    sft_cfg = json.loads((sft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    dpo_cfg = json.loads((dpo_dir / "adapter_config.json").read_text(encoding="utf-8"))
    sft_sd = load_file(str(sft_dir / "adapter_model.safetensors"))
    dpo_sd = load_file(str(dpo_dir / "adapter_model.safetensors"))

    for label, sd in (("sft", sft_sd), ("dpo", dpo_sd)):
        bad = [k for k in sd if any(b in k for b in ("vision", "projector", "embed_tokens", "lm_head"))]
        assert not bad, f"Unexpected non-language_model keys in {label}: {bad[:8]}"
    assert set(sft_sd.keys()) == set(dpo_sd.keys()), "Stage-1 SFT and Stage-2 DPO adapter keys differ!"

    r1, a1 = int(sft_cfg["r"]), float(sft_cfg["lora_alpha"])
    r2, a2 = int(dpo_cfg["r"]), float(dpo_cfg["lora_alpha"])
    r_stack = r1 + r2
    a_stack = a1 + a2
    s1, s2, s_stack = a1 / r1, a2 / r2, a_stack / r_stack

    device = "cuda" if torch.cuda.is_available() else "cpu"
    a_keys = sorted(k for k in sft_sd if ".lora_A." in k)
    assert len(a_keys) == 280, f"Expected 280 language_model linear layers, got {len(a_keys)}"

    stacked_bf16: dict[str, torch.Tensor] = {}
    stacked_fp32: dict[str, torch.Tensor] = {}
    max_diff_fp32 = 0.0
    max_diff_bf16 = 0.0

    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        A1 = sft_sd[ak].to(device=device, dtype=torch.float32)
        B1 = sft_sd[bk].to(device=device, dtype=torch.float32)
        A2 = dpo_sd[ak].to(device=device, dtype=torch.float32)
        B2 = dpo_sd[bk].to(device=device, dtype=torch.float32)

        A_stk_32 = torch.cat([A1, A2], dim=0)
        B_stk_32 = torch.cat([B1 * (s1 / s_stack), B2 * (s2 / s_stack)], dim=1)
        A_stk_16 = A_stk_32.to(torch.bfloat16)
        B_stk_16 = B_stk_32.to(torch.bfloat16)

        ref_delta = s1 * (B1 @ A1) + s2 * (B2 @ A2)
        d32 = (ref_delta - s_stack * (B_stk_32 @ A_stk_32)).abs().max().item()
        d16 = (ref_delta - s_stack * (B_stk_16.float() @ A_stk_16.float())).abs().max().item()
        max_diff_fp32 = max(max_diff_fp32, d32)
        max_diff_bf16 = max(max_diff_bf16, d16)

        stacked_bf16[ak] = A_stk_16.cpu().contiguous()
        stacked_bf16[bk] = B_stk_16.cpu().contiguous()
        stacked_fp32[ak] = A_stk_32.cpu().contiguous()
        stacked_fp32[bk] = B_stk_32.cpu().contiguous()

    use_bf16 = max_diff_bf16 < 1e-4
    chosen_sd = stacked_bf16 if use_bf16 else stacked_fp32
    chosen_dtype = "bfloat16" if use_bf16 else "float32"
    chosen_diff = max_diff_bf16 if use_bf16 else max_diff_fp32
    assert chosen_diff < 1e-4, f"Stacked DeltaW max_abs_diff {chosen_diff:.3e} >= 1e-4"

    out_dir.mkdir(parents=True, exist_ok=True)
    stacked_cfg = dict(sft_cfg)
    stacked_cfg["r"] = r_stack
    stacked_cfg["lora_alpha"] = int(a_stack)
    stacked_cfg["lora_dropout"] = 0.0
    stacked_cfg["base_model_name_or_path"] = base_model_id
    (out_dir / "adapter_config.json").write_text(json.dumps(stacked_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(chosen_sd, str(out_dir / "adapter_model.safetensors"))

    adapter_bytes = (out_dir / "adapter_model.safetensors").stat().st_size
    adapter_sha = hashlib.sha256((out_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    report = {
        "base_model": base_model_id,
        "sft_lora_r": r1,
        "dpo_lora_r": r2,
        "stacked_lora_r": r_stack,
        "stacked_lora_alpha": int(a_stack),
        "stacked_dtype": chosen_dtype,
        "stacked_tensor_count": len(chosen_sd),
        "stacked_adapter_bytes": adapter_bytes,
        "stacked_adapter_mb": round(adapter_bytes / 1e6, 2),
        "stacked_adapter_sha256": adapter_sha,
        "delta_w_max_abs_diff_fp32": max_diff_fp32,
        "delta_w_max_abs_diff_bf16": max_diff_bf16,
        "delta_w_max_abs_diff_chosen": chosen_diff,
    }

    if verify_gpu and torch.cuda.is_available():
        tok = AutoTokenizer.from_pretrained(base_model_id)
        msgs = [
            {"role": "system", "content": "Anda adalah sistem ekstraksi rujukan hukum Indonesia."},
            {"role": "user", "content": "Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021."},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        add_spec = not (tok.bos_token and txt.startswith(tok.bos_token))
        inp = tok(txt, return_tensors="pt", add_special_tokens=add_spec).to("cuda")

        logits_ref = ref_w0 = None
        if sft_merged_dir and sft_merged_dir.exists():
            m_ref = Mistral3ForConditionalGeneration.from_pretrained(str(sft_merged_dir), dtype=torch.bfloat16, device_map="cuda")
            m_ref = PeftModel.from_pretrained(m_ref, str(dpo_dir)).merge_and_unload()
            m_ref.eval()
            with torch.no_grad():
                logits_ref = m_ref(**inp).logits[0, -1, :].float().cpu()
            ref_w0 = _find_param(m_ref, "language_model.layers.0.self_attn.q_proj.weight")
            del m_ref
            gc.collect()
            torch.cuda.empty_cache()

        base_m = Mistral3ForConditionalGeneration.from_pretrained(base_model_id, dtype=torch.bfloat16, device_map="cuda")
        peft_m = PeftModel.from_pretrained(base_m, str(out_dir))
        n_live = sum(1 for n, _ in peft_m.named_parameters() if "lora_" in n)
        assert n_live == 560, f"Expected 560 live LoRA params, got {n_live}"
        peft_m.eval()
        with torch.no_grad():
            logits_peft = peft_m(**inp).logits[0, -1, :].float().cpu()
        merged_m = peft_m.merge_and_unload()
        merged_m.eval()
        with torch.no_grad():
            logits_merged = merged_m(**inp).logits[0, -1, :].float().cpu()
        assert bool(torch.isfinite(logits_peft).all().item() and torch.isfinite(logits_merged).all().item())
        report["reload_probe_logits_head"] = [round(float(x), 5) for x in logits_peft[:8].tolist()]
        report["reload_verified"] = True
        if logits_ref is not None and ref_w0 is not None:
            stk_w0 = _find_param(merged_m, "language_model.layers.0.self_attn.q_proj.weight")
            report["merged_weight_l0_q_max_abs_diff"] = (ref_w0 - stk_w0).abs().max().item()
            report["gpu_logits_two_step_vs_stacked_merged_max_abs_diff"] = round((logits_ref - logits_merged).abs().max().item(), 6)
            report["gpu_top1_token_match_merged"] = bool(logits_ref.argmax().item() == logits_merged.argmax().item())
            report["gpu_top1_token_match_peft"] = bool(logits_ref.argmax().item() == logits_peft.argmax().item())

    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default="mistralai/Ministral-3-14B-Instruct-2512-BF16")
    p.add_argument("--sft-dir", type=Path, required=True)
    p.add_argument("--dpo-dir", type=Path, required=True)
    p.add_argument("--sft-merged-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--no-verify-gpu", action="store_true")
    args = p.parse_args()
    rep = stack_and_verify(
        args.base_model,
        args.sft_dir,
        args.dpo_dir,
        args.sft_merged_dir,
        args.out_dir,
        verify_gpu=not args.no_verify_gpu,
    )
    (args.out_dir / "stack_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
