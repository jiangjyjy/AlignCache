# AlignCache for MiniMax-H3

Experimental AlignCache runners for MiniMax-H3 text-to-video-and-audio (T2VA) generation
through Diffusers:

- `aligncache_generate.py`: `off` and `trace` modes. `off` runs exact upstream denoising;
  `trace` keeps every Transformer evaluation exact and only records counterfactual
  prediction and risk statistics.
- `aligncache_accelerate.py`: closed-loop AlignCache acceleration, following the Wan2.1
  controller.
- `comfyui_nodes.py`, `__init__.py`: optional ComfyUI node (`AlignCacheH3ComfyTrace`).

## Dependency

The runners require Diffusers at the pinned commit
`9558d918ba740dc8aa18bb06da423ee1aac9fef3`:

```bash
pip install "git+https://github.com/huggingface/diffusers.git@9558d918ba740dc8aa18bb06da423ee1aac9fef3"
```

Only the resident BF16 CUDA path is supported. Weights are loaded from
`MiniMaxAI/MiniMax-H3` by default; pass `--model_id` to use a local snapshot.

## Usage

Trace mode:

```bash
python AlignCache4MiniMaxH3/aligncache_generate.py \
  --prompt "A drummer plays a fast rhythm on a dimly lit stage." \
  --aligncache_mode trace \
  --trace_jsonl ./results/h3_trace.jsonl \
  --summary_json ./results/h3_summary.json \
  --output ./results/h3_trace.mp4
```

Accelerated generation:

```bash
python AlignCache4MiniMaxH3/aligncache_accelerate.py \
  --prompt "A drummer plays a fast rhythm on a dimly lit stage." \
  --summary_json ./results/h3_aligncache_summary.json \
  --output ./results/h3_aligncache.mp4
```

Defaults: `--num_frames 124`, `--num_inference_steps 20`, `--seed 42`.

## ComfyUI

Copy this whole directory into `ComfyUI/custom_nodes/AlignCacheMiniMaxH3Trace` and
restart ComfyUI.
