# AlignCache for Qwen-Image-2.1

A ComfyUI `MODEL -> MODEL` acceleration node. It reduces Transformer forward passes by
predicting part of the model output, while keeping the native sampler updates, VAE and
prefix KV cache unchanged. Two paths are provided: the paper-adapted `paper` path and the
earlier frozen `legacy` path.

## Installation and Usage

Copy or link this whole directory to `ComfyUI/custom_nodes/AlignCache4QwenImage21` and
restart ComfyUI. The node uses the existing Torch installation and has no extra inference
dependencies. The node name is `AlignCacheQwenImage21`.

- Main path: [text-to-image workflow](workflows/qwen21_t2i_paper.json). It uses CFG=1; to
  test the two-branch case, set the KSampler CFG to 2.
- Previous fixed preset: [legacy workflow](workflows/qwen21_t2i_aligncache.json).
- Native baseline: in the same workflow, set the AlignCache `mode` to `off` and keep the
  prompt, seed, CFG and sampler settings identical.
- The [edit workflow](workflows/qwen21_edit_aligncache.json) is for trace and exact
  fallback only; edit acceleration is not enabled yet.
- Files with the `_api.json` suffix are for automated evaluation. A newly created node
  defaults to `trace` mode with a zero threshold.

Acceleration is validated only for **static VRAM, 1024x1024, 25-step Euler/simple,
batch=1, int8 convrot**. Launch ComfyUI with `--disable-dynamic-vram`; the default prefix
KV cache is left unchanged. When timing repeated runs with the same seed, change
`run_nonce` so that ComfyUI does not reuse the cached sampling result. First-run load time
is not comparable with warm sampling time.

## Fixed Configuration

| Setting | paper | legacy |
| --- | --- | --- |
| advanced_config | `preset:paper_qwen` | `preset:fixed_t2i` |
| base_threshold | 0.12 | 0.12 |
| max_consecutive_skips | 4 | 4 |
| warmup / tail | 5 / 2 | 5 / 2 |
| predictor | scaled_output_momentum | time_normalized_output |
| beta | per phase 0.2 / 0.4 / 0.2 | 0.4 |
| CFG | single condition or positive/negative pair; tested 1 and 2 | 1 |

Presets resolve to `presets/*_advanced.json` in this directory and do not depend on
absolute machine paths; a custom JSON path can also be given.
`mode=trace` returns the native output and records shadow decisions; `mode=on` enables
prediction. A threshold or global skip limit of 0 keeps every step exact.

## Implementation

| File | Role |
| --- | --- |
| `__init__.py` | Lightweight node registration; does not import Torch or Comfy during discovery |
| `comfyui_nodes.py` | MODEL cloning, sampling lifecycle, single-condition and paired wrappers, node parameters |
| `aligncache_accelerate.py` | Predictors, risk budget, exact anchors, phase feedback, two-branch anchor correction |
| `runtime.py` | Compatibility checks, condition content signatures, JSONL and summary logging |
| `benchmark.py` | Optional standalone measurement node for actual forward passes and sampling time |

The `paper` path adds the per-phase cache age caps, CFG-composed relative MSE, bounded
per-phase threshold adjustment, independent momentum for the two branches, and
unconditional-branch anchor correction described in the paper. Only budget-triggered
exact computations feed back into the controller, and predictions never overwrite real
anchors.

The native Qwen output is a velocity `v`, and the denoised result is `x0 = x - sigma*v`.
This adaptation predicts the normalized denoising residual `(x0-x)/sigma = -v`, which is
equivalent to working in velocity space and avoids computing `v-x` directly. Decisions are
made per logical condition at Comfy's conditioning batch boundary, so they do not depend
on how CFG branches are batched, split or ordered. With CFG=1 the method reduces to a
single branch and makes no extra unconditional model call. The `paper` path uses MSE;
`legacy` keeps the original relative L2.

Changes in model, condition or schedule, as well as unsupported combinations, fall back to
exact computation and the reason is logged. Acceleration is not yet enabled for
DynamicVRAM, edit `on` mode, conditioning partitions, masks, or unknown
samplers/hooks/wrappers. The validated ComfyUI commit is
`b0f4b7b294ce482a2e071d9d762c133d38c7aa07`.

## Validation and Testing

On an RTX 3090, the `paper` path with CFG=1 gives 2.11-2.26x sampling speedup and
29.49-42.84 dB PSNR on three cases; one CFG=2 case gives 2.25x and 39.53 dB. These are
small warm-run regression checks and do not guarantee speed or quality for arbitrary
prompts. The earlier `legacy` results on 10 cases give a median sampling speedup of 2.28x
and a median PSNR of 33.47 dB.

From the repository root:

```bash
COMFYUI_ROOT=/path/to/locked/ComfyUI python -m pytest tests -q
```

The tests cover prediction, budgeting and feedback, the real ComfyUI CPU path, CFG
batching and splitting, condition invalidation, native KV cleanup, and benchmark data
pairing.
