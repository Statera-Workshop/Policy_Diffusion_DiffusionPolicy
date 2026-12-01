# Policy_Diffusion_DiffusionPolicy

**Diffusion Policy on PushT and SoC-Reach - tensor test and convergence (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). Policy repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Method

LeRobot 0.7.0 `DiffusionPolicy` (official configuration and training preset; ResNet-18 image encoder, 1-D conditional U-Net denoiser, DDPM). Trained from scratch, batch 32.

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**PushT** (`lerobot/pusht`, MIT): 206 episodes / 25,650 frames, 96 x 96 image + 2-D state, 2-D target-position action, one instruction; last 10 % of episodes held out for the offline loss (`--dataset.eval_split=0.1`). Closed loop: `lerobot-eval` in `gym-pusht` on every saved checkpoint, env seeds from 100000 (disjoint from training), 50 episodes on the curve and 200 episodes at the published checkpoints; success = target coverage >= 95 %, *max coverage* = mean of the per-episode maximum coverage.

**SoC-Reach** (generated, `code/socreach.py`): Level-1 synthetic scene with six unique (shape, colour) primitives, an agent ring and an instruction naming one object (*move to the red T-shape*); 2,000 expert episodes / 24,947 frames (seeds 777000+). Closed loop on 200 unseen scenes (seeds 990000+): *success* = reach the instructed object; with the instruction swapped to another object of the same scene, *follow* = reach the newly named object and *habit* = reach the original target. A policy that ignores language cannot follow above chance; the expert oracle gives success = follow = 1.000 (evaluation gate).

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results

### PushT (mean of seeds; range in brackets)

| Run | Budget (steps) | Seeds | Final success, % (range) | Episodes | Final max coverage | Best success on the 50-episode curve, % (step) | Held-out loss: min (step) -> final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pusht_diffusion` | 20000 | 2 | 36.0% (4.0) | 50 | 0.874 (0.029) | 36.0 (20000) | 0.042 (3500) -> 0.142 |
| `pusht_diffusion_60k` | 60000 | 2 | 40.0% (5.0) | 200 | 0.873 (0.018) | 46.0 (57500) | 0.043 (4500) -> 0.257 |

**Finding.** Converges on PushT with both seeds and both budgets: 36.0 % success at 20000 steps (50 episodes) and 40.0 % at 60000 steps (200 episodes), max coverage 0.87. The held-out denoising loss reaches its minimum early (0.043) and then rises to 0.257 while closed-loop success keeps improving: on a 206-episode dataset the denoising loss is not a convergence measure for the policy; the closed-loop curve is.

### SoC-Reach language grounding (200 scenes, last checkpoint)

| Run | Execution | Seeds | Success, own instruction (range) | Follow, swapped instruction (range) | Habit, swapped (range) | Best follow (step) |
| --- | --- | --- | --- | --- | --- | --- |
| `socreach_diffusion` | checkpoint value | 2 | 0.072 (0.035) | 0.055 (0.000) | 0.070 (0.020) | 0.073 (4000) |

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `diffusion_pusht_v3` | **PASS** | PASS | PASS | INFO | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 4.931 | - |  |

## Weights

Release **v1.0** (2 files, SHA-256 in `SHA256SUMS.txt`): `pusht_diffusion_s777_60k.tar` (60000 steps), `pusht_diffusion_s778_60k.tar` (60000 steps) - the LeRobot `pretrained_model` folder of the last checkpoint, including the normaliser statistics.

```python
import tarfile; tarfile.open('pusht_diffusion_s777_60k.tar').extractall('.')
from lerobot.policies.factory import get_policy_class
policy = get_policy_class('diffusion').from_pretrained('pusht_diffusion_s777_60k')
```

**Licence.** Code, documentation and the released weights of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). LeRobot (used unchanged, not included) is Apache-2.0; PushT data MIT. See THIRD_PARTY.md.

## Run

```bash
bash code/setup_env.sh
python code/tensor_test_lerobot.py --name diffusion_pusht --type diffusion --repo lerobot/pusht
bash code/run_lerobot.sh pusht_diffusion_s777 --policy.type=diffusion --dataset.repo_id=lerobot/pusht --dataset.eval_split=0.1 --steps=60000 --seed=777 --env_eval_freq=0
python code/eval_ckpts.py --run pusht_diffusion_s777
```
Exact arguments of every run: `results/runs/<run>/train_config.json`.
