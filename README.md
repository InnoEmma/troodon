# troodon

A compact vision-language-action model: a frozen VLM backbone with a flow-matching action expert, implemented in plain PyTorch.

**Status.** Work in progress. The action expert's transformer block is implemented and tested. No training has run yet.

![troodon architecture](assets/architecture.png)

## What I'm building

troodon takes camera images, a language instruction and proprioception, and predicts the next 50 actions. The vision-language backbone is frozen: SigLIP-base for images and SmolLM2-360M for text, 453M parameters. What I train is a 141.6M action expert plus a 4.08M projector.

| Component | Parameters | Trained |
|---|---:|---|
| SigLIP-base + SmolLM2-360M | 453.0M | frozen |
| Projector | 4.08M | yes |
| Action expert (12 blocks) | 141.58M | yes |
| Time embedding, heads, final norm | 1.34M | yes |
| Total | 600.0M | 147.0M trainable |

The expert is 12 pre-norm transformer blocks at d=1024 with 16 query heads, 8 KV heads and d_ff=2816. It is trained with flow matching over action chunks of 50 steps; sampling uses 10 Euler steps. Each action is 14-dimensional: delta end-effector pose and gripper, 7 per arm.

I evaluate by task success rate with confidence intervals in simulation. This project uses no hardware.

## Repository contents

- `model.py`: RMSNorm, RoPE, grouped-query attention, SwiGLU, the pre-norm block, and the 12-block stack.
- `data.py`: `ChunkDataset` and `make_chunk` for the Lift replays — image, 16-number proprio, (H, 7) action chunk, mask.
- `tests/test_block.py`: six tests.

```bash
pip install -r requirements.txt
python -m pytest tests/test_block.py -q
```

The tests check the RoPE relative-position property, RMSNorm scale invariance, the causal mask, output shapes, gradients through the stack, the invalid head-divisibility case, and the parameter count.

## Lift data (task 01)

The ACT-style chunking baseline uses the robomimic v0.1 Lift proficient-human dataset (200 demos; recorded on robosuite 1.4.1). The raw file stores states and actions but no images. For the first 50 demos, each recorded state is loaded into a robosuite 1.5.2 / MuJoCo 3.3.7 Lift environment and rendered from the agentview camera at 84×84: 2,476 frames, one per action.

`data.py` builds the training samples from those replays. `ChunkDataset(files, mean, std, H)` returns an image (3×84×84 float32), 16-number proprio, an (H, 7) action chunk and a validity mask. The demos are split by episode — demo_0…44 train (2,239 frames), demo_45…49 test (237) — and actions are normalised with mean/std computed on the train split only. Chunks are zero-padded past the end of a demo and the mask marks the real rows.

## Block details

| | |
|---|---|
| Norm | RMSNorm, pre-norm |
| Position | RoPE, base 100000 |
| Attention | GQA, 16 query / 8 KV heads, d_head 64 |
| MLP | SwiGLU, d_ff 2816, no bias |
| Dropout | 0 |
| Context | 512 |

Count per block: q and o 2 · 1024² = 2,097,152; k and v 2 · 1024 · 512 = 1,048,576; SwiGLU 3 · 1024 · 2816 = 8,650,752; two norm gains 2,048. That is 11,798,528 per block and 141,582,336 for the stack.

## Next

The next step is an action-chunking baseline on MuJoCo Lift: a policy that predicts a chunk of actions, compared with a single-step policy at equal parameter count, with success rates and confidence intervals. After that: small diffusion and flow-matching experiments, a LIBERO evaluation harness, and training the action expert on the frozen backbone.
