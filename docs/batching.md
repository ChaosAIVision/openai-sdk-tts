# Dynamic batching — investigation & status

**Status: dynamic batching is NOT available with the current ONNX exports.**
Decoding is single-item. Throughput scales with parallel instances, not batching.

This document records why, with the evidence, so the decision isn't re-litigated.

## TL;DR

- OmniVoice (PyTorch, k2-fsa) batches fine — it uses **FlexAttention** with a
  hard boolean mask, so padding gets exactly zero attention weight.
- **FlexAttention cannot be exported to ONNX.** During export the masking
  degraded to a *soft / incomplete* bias, so **padded positions leak** into real
  positions. Batching variable-length sequences therefore produces wrong audio.
- Verified on **both** available exports (VN-finetuned and base). Both leak.
- For throughput, use `instance_group count > 1` (concurrency), not batching.

## Why it matters

OmniVoice runs a 32-step iterative decode. To batch N requests, you pad their
prompt sequences to a common length and run them together; the attention mask
must make each real token ignore the padding of shorter sequences. If padding
leaks, every shorter sequence in the batch is corrupted.

## Evidence

All tests on CPU ONNX Runtime, deterministic greedy decode.

1. **`attention_mask` is consumed** (not a dead input): 28 `Cast` nodes in
   `omnivoice_step.onnx` (= one per Qwen3 layer). An earlier "mask is ignored"
   guess was wrong — it came from a uniform-mask test fooled by softmax's
   invariance to a constant shift.

2. **The mask has *some* effect** (differential test): blocking half the keys
   changed logits by `max |Δ| = 11.5`. So it is wired in and does *something*.

3. **But it does not cleanly remove padding** (decisive test): run a sequence of
   length L standalone, then embed it in a length-2L tensor with the padding
   masked out, and compare the real-position logits:

   | Export | right-pad Δmax | left-pad Δmax |
   |--------|---------------|---------------|
   | `ChaosAIVision/...vn-en` (4D bool mask) | 45.6 | — |
   | `gluschenko/omnivoice-onnx` (2D mask + position_ids) | 44.7 | 52.3 |

   Clean masking would give Δ≈0. Both leak by ~45–52. Non-padded full-attention
   rows, by contrast, match **exactly** (Δ=0.000).

4. **End-to-end confirmation:** a ported batched decoder (OmniVoice's 2B-CFG
   padded logic) produced audio with **~0 correlation** to the single-item output
   for the same text. Removed it.

## Root cause (in the OmniVoice source)

`OmniVoice/omnivoice/models/omnivoice.py`:

```python
46: from torch.nn.attention.flex_attention import create_block_mask
...
401: attention_mask = create_block_mask(...)   # FlexAttention block mask
```

FlexAttention applies a **hard** mask (`-inf` → zero weight). It is a
PyTorch-compiled construct with **no ONNX equivalent**, so export replaces it with
a fallback attention where the boolean mask becomes a soft additive bias (0/1
rather than 0/−inf), or the block structure is lost. The model is fine; the
**export** is the limitation. (The source even hints at this: it suggests
`attn_implementation="sdpa"` when FlexAttention is unavailable.)

## Models evaluated

| Export | Base | I/O | Generates? | Batches? |
|--------|------|-----|-----------|----------|
| `ChaosAIVision/omni-onnx-finetunned-vn-en` ✅ in use | VN-finetuned | 4D bool attn mask | ✅ | ❌ leaks |
| `gluschenko/omnivoice-onnx` (rejected) | base Qwen3-0.6B, 600+ langs, qint8 variants | 2D mask + position_ids | ✅ | ❌ leaks |

We kept the VN-finetuned one for Vietnamese quality. The base export was smaller
(qint8 ~612 MB) but weaker for Vietnamese and **also** could not batch.

## Throughput today: concurrency, not batching

Triton has two independent levers; only the second is usable here:

- `dynamic_batching` (fuse requests into one forward) — **needs the model to
  handle a batch**; ours can't (padding leak). Unusable.
- `instance_group count: N` (run N copies in parallel) — **needs nothing from the
  model**; each instance decodes one request correctly. **This is our scaling
  lever.**

```protobuf
instance_group [ { count: 2  kind: KIND_GPU } ]
```

Cost: each instance loads its own model copy → **VRAM × N**. Pick N ≈ free VRAM ÷
per-instance footprint (step model ~2.5 GB fp32 + overhead). The per-instance
`threading.Lock` in `model.py` does not block across instances.

Because OmniVoice does a **fixed 32 steps** for every request (they finish
together), static batching's main win would be amortizing forwards — but
in-flight/continuous batching's headline benefit (handling requests that finish
at different times) is largely moot here. So concurrency captures most of the
realistic multi-user benefit.

## Future options (if true batching is needed)

**A — re-export, stay torch-free (lightest).** Re-export *only* the Qwen3
transformer to ONNX with `attn_implementation="sdpa"` so the mask becomes a
proper additive `-inf`. Then Triton `dynamic_batching` (static batching) works
with the existing python/onnxruntime backend. Verify with the padding test above
(expect Δ≈0). A batched NumPy decode loop was already prototyped and can be
re-added once the export masks cleanly.

**B — TensorRT-LLM (heaviest, most dynamic).** Run the transformer through a
TRT-LLM engine (cf. `github.com/tlitech/omnivoice-trtllm`, which monkey-patches
`llm.forward`). Gives proper attention + **continuous/in-flight batching** +
~1.4–1.8× speedup. Costs: **not torch-free**, per-GPU engine compilation, and a
different Triton image (`tritonserver:XX.XX-trtllm-python-py3`). The current
machine's Triton image (`25.01-py3`) has the `tensorrt` backend but **not**
`tensorrtllm` and no `tensorrt_llm` package — so B requires new infrastructure.

> Note: ONNX inference does not need the `onnxruntime` *backend* — our python
> backend `pip install onnxruntime-gpu` works in any image with a python backend,
> including the TRT-LLM image. So A's ONNX codec can coexist with B's TRT-LLM
> transformer in one image if a hybrid is ever pursued.

## Recommendation

Keep single-item + `instance_group` concurrency for now (simple, torch-free, uses
existing infra). Pursue **A** if/when measured load needs batching and torch-free
is a hard requirement; pursue **B** only at large scale where the TRT-LLM
operational cost is justified.
