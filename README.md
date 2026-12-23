<div align="center">

# LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2609.36371-b31b1b.svg)](https://arxiv.org/abs/2609.36371)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

Official implementation of **LatentSift** — a token-free, execution-free filter that verifies software engineering agents with the hidden states the policy already produced. LatentSift replaces the LLM-based first stage of hybrid verification: every candidate trajectory is represented by its *reasoning*, *observation* and *function-call* states, compared with positive and negative banks from successful and unsuccessful training trajectories, and the distance scores are fused with a learned linear score to decide which candidates reach the execution-based stages.

This repository contains the policy server that records these states while the candidates are generated, the bank and linear-scorer pipeline, and the hybrid verification used in the paper, for DeepSWE-Preview on the R2E-Gym scaffold on SWE-bench Verified.

## Overview

Test-time scaling improves software engineering agents by generating multiple candidate trajectories and selecting the best one, but verifying and selecting among these long interactions can consume as many tokens as generation itself. Existing hybrid workflows first apply an LLM-based execution-free (EF) verifier to every candidate before running tests. LatentSift replaces this first stage with a token-free, execution-free filter built on hidden states the policy already produces while generating the candidates: each candidate is represented by its reasoning, observation and function-call states, compared with positive and negative banks collected from successful and unsuccessful trajectories during policy training, and the distance scores are fused with a learned linear score to retain promising candidates for the execution-based stages.

<div align="center">
<img src="figures/main_figure.png" width="100%" alt="LatentSift verification pipeline: expert bank buildup during policy training, candidate pickup at inference, verification token-cost comparison, and score aggregation with channel fusion"/>
</div>

On SWE-bench Verified, across three agents and two policy sizes, LatentSift cuts EF-verifier tokens by **66.6–81.0%** and total verification tokens (including test generation) by **49.1–62.1%** at K=16, while hybrid Best@16 matches or improves on each agent's reference workflow, rising from **59.26%** to **60.06%** on DeepSWE-Preview.

<div align="center">
<img src="figures/verification_tokens.gif" width="100%" alt="Existing hybrid verification versus LatentSift hybrid verification, stage by stage, with the tokens each stage spends per task on DeepSWE-Preview at K = 16"/>
<br/>
<em>Where the verification tokens go, stage by stage (per task, DeepSWE-Preview, K = 16).</em>
</div>

## Requirements

Tested versions (Python 3.11; see `requirements.txt`):

```
torch==2.11.0
transformers==5.9.0
numpy==2.3.5
pandas==3.0.3
pyarrow==24.0.0
vllm==0.21.0        # serves the EF verifier
litellm==1.86.1     # EF-verifier client
datasets==2.19.0
```

Install:

```bash
pip install -r requirements.txt
```

The agent, its sandboxes and the execution-based verification come from [R2E-Gym](https://github.com/R2E-Gym/R2E-Gym) at commit `0d94c4e` with [generation/r2egym_patch/r2egym.patch](generation/r2egym_patch/r2egym.patch) applied (trajectory key on every LLM request, an Apptainer runtime, and the execution-test runners). Install it into the same environment:

```bash
git clone https://github.com/R2E-Gym/R2E-Gym && cd R2E-Gym && git checkout 0d94c4e
git apply <path-to-this-repo>/generation/r2egym_patch/r2egym.patch && pip install -e .
```

Sandboxes run with Docker by default. `BACKEND=apptainer` runs them without a Docker daemon: images and their sandboxes are cached in `R2EGYM_SIF_DIR` (default `~/.cache/r2egym/sif`), and the sandboxes install `chardet-4.0.0-py2.py3-none-any.whl` (from PyPI) offline from `$R2EGYM_SIF_DIR/wheels`.

## Models

- **Policy** — [agentica-org/DeepSWE-Preview](https://huggingface.co/agentica-org/DeepSWE-Preview), served by [generation/serve_policy.py](generation/serve_policy.py), an OpenAI-compatible server that records the channel states from the forward passes that generate each trajectory. `--layer 64` below is DeepSWE-Preview's last transformer layer.
- **EF verifier** — [agentica-org/DeepSWE-Verifier](https://huggingface.co/agentica-org/DeepSWE-Verifier), a LoRA adapter served with vLLM: the LLM verifier of the hybrid workflow (Stage 1 of the original workflow, the final stage with LatentSift).
- **Generated tests** — the released [R2E-Gym/R2E-TestgenAgent-Patches](https://huggingface.co/datasets/R2E-Gym/R2E-TestgenAgent-Patches) by default; `R2E_TESTGEN_PATCHES=<parquet>` (columns `docker_image`, `test_patches`) selects others.
- **Positive / negative banks and the linear scorer** — built once per policy from outcome-labelled training rollouts ([Training](#training)).

## Candidate generation

[generation/run_deepswe_agent.sh](generation/run_deepswe_agent.sh) starts `serve_policy.py` and runs the R2E-Gym agent against it `N_RUNS` times over the selected tasks (one trajectory file per run):

```bash
R2E_DIR=<R2E-Gym> bash generation/run_deepswe_agent.sh
```

The patched agent sends each request with its trajectory key, `<instance_id>#<rollout_idx>` (`rollout_idx` is the run number minus one), and the server records states only for requests that carry one: observation states from the prefill of the next turn, reasoning and function-call states from the decoding steps, one fragment per turn. [scripts/assemble_states.py](scripts/assemble_states.py) later joins the fragments to the trajectories by this key.

| Variable | Default | |
|---|---|---|
| `DATASET`, `SPLIT` | `R2E-Gym/SWE-Bench-Verified`, `test` | tasks |
| `N_TASKS`, `N_RUNS` | `500`, `16` | task instances, runs (candidates per instance) |
| `MAX_STEPS`, `WORKERS` | `100`, `48` | agent steps per trajectory, parallel sandboxes |
| `GPUS_PER_REPLICA` | `1` | GPUs that hold one copy of the policy |
| `BACKEND` | `docker` | `docker` or `apptainer` |
| `TRAJ_DIR`, `FRAG_DIR` | `./traj/deepswe`, `./states/frag/deepswe` | trajectories (`deepswe_run<N>_T1.0.jsonl`), state fragments |

In a batch script, make the launcher the last command and start it with `exec` (`exec bash generation/run_deepswe_agent.sh`), so that it stops the server and lets it write its last fragments when the job ends.

## Training

The banks and the linear scorer are built once per policy from outcome-labelled training rollouts recorded the same way, e.g. on R2E-Gym's training tasks:

```bash
R2E_DIR=<R2E-Gym> DATASET=R2E-Gym/R2E-Gym-Subset SPLIT=train TRAJ_DIR=traj/train FRAG_DIR=states/frag/train \
    bash generation/run_deepswe_agent.sh

python scripts/assemble_states.py --fragments 'states/frag/train/*.pt' --trajectories 'traj/train/*_T1.0.jsonl' \
    --out_dir states/bank
python scripts/build_bank.py --states states/bank --layer 64 --out_dir banks/deepswe
python scripts/train_linear_scorer.py --states states/bank --out heads/deepswe.pt
```

`build_bank.py` writes `bank_pos.pt` and `bank_neg.pt` (the states of successful and unsuccessful trajectories, per channel); `train_linear_scorer.py` keeps the checkpoint with the best validation loss.

## Evaluation

### 1. Candidates and their states

Generate 16 trajectories per SWE-bench Verified task instance ([Candidate generation](#candidate-generation)), then:

```bash
python scripts/assemble_states.py --fragments 'states/frag/deepswe/*.pt' --trajectories 'traj/deepswe/*_T1.0.jsonl' \
    --out_dir states/deepswe
```

### 2. LatentSift filter scores

```bash
python scripts/score_distance.py --bank_dir banks/deepswe --states states/deepswe --layer 64 --out scores/deepswe_distance
python scripts/score_linear_scorer.py --head heads/deepswe.pt --states states/deepswe --out scores/deepswe_linear.parquet
python scripts/filter_candidates.py --distance scores/deepswe_distance.parquet --linear scores/deepswe_linear.parquet \
    --out scores/deepswe_filter.parquet
```

`deepswe_filter.parquet` holds each candidate's `filter_score` and whether Stage 1 retains it.

### 3. Hybrid verification and Best@K

```bash
# Stages 2-3: regression tests and generated tests on every candidate (sandboxes as above);
# the results are written into the trajectory files
R2E_DIR=<R2E-Gym> TRAJ_GLOB='traj/deepswe/*_T1.0.jsonl' bash tts/run_execution_tests.sh

# EF verifier: P(YES) and tokens (input + output) per candidate
vllm serve <base model of agentica-org/DeepSWE-Verifier> --enable-lora --max-lora-rank 64 \
    --lora-modules verifier=agentica-org/DeepSWE-Verifier --max-model-len 81920 \
    --hf-overrides '{"rope_scaling": {"rope_type": "yarn", "factor": 2.5, "original_max_position_embeddings": 32768}}' &
# once the server is up:
python tts/score_ef_verifier.py --glob 'traj/deepswe/*_T1.0.jsonl' --model openai/verifier \
    --tokenizer agentica-org/DeepSWE-Verifier --out scores/deepswe_ef.parquet

# one table with every signal, including the LatentSift filter score
python tts/build_cascade_table.py --glob 'traj/deepswe/*_T1.0.jsonl' --ef scores/deepswe_ef.parquet \
    --distance scores/deepswe_distance.parquet --linear scores/deepswe_linear.parquet --out cascade_deepswe.parquet

# Best@K, Oracle Pass@K and verification tokens for K = 1..16: original hybrid vs LatentSift at Stage 1
python tts/hybrid_cascade.py --table cascade_deepswe.parquet --out bestk_deepswe.json
```

### Outputs

```
states/{bank,deepswe}/            # assembled states: shard_*.pt + index.json, from assemble_states.py
banks/deepswe/bank_{pos,neg}.pt   # positive / negative banks
heads/deepswe.pt                  # linear scorer
scores/deepswe_{distance,linear,filter}.parquet, scores/deepswe_ef.parquet
cascade_deepswe.parquet           # one row per candidate with every signal the cascade reads
bestk_deepswe.json                # Best@K results
```

`bestk_deepswe.json` lists, for each K, Oracle Pass@K and random selection, and for each arm (`official`: the original hybrid workflow with the EF verifier at Stage 1; `filter_score`: LatentSift at Stage 1) Best@K, EF-verifier tokens, total verification tokens including test generation, and oracle retention after Stage 1.

## Code Pointers

- `TurnRecorder` ([latentsift/states.py](latentsift/states.py)) — collects the three channel states inside [generation/serve_policy.py](generation/serve_policy.py) as the policy generates: observation states from the prefill of the next turn, reasoning and function-call states from the decoding steps; `select_fragments` and `assemble` turn a trajectory's fragments into one record.
- `reasoning_spans`, `action_spans`, `token_channels` ([latentsift/channels.py](latentsift/channels.py)) — split a turn into the reasoning and function-call channels.
- `ExperienceBank` ([latentsift/bank.py](latentsift/bank.py)) — standardised per-step states of one outcome, per channel, with nearest-neighbour distances.
- `step_margins`, `step_weighted`, `min_rank_fusion` ([latentsift/distance.py](latentsift/distance.py)) — per-step margin d<sub>neg</sub> − d<sub>pos</sub>, step-weighted trajectory score per channel, and the fusion of the three channels by their within-instance ranks.
- `LinearScorer` ([latentsift/linear_scorer.py](latentsift/linear_scorer.py)) — the learned linear score over the reasoning and function-call states of all the policy's layers.
- `filter_scores`, `stage1_keep` ([latentsift/fusion.py](latentsift/fusion.py)) — the LatentSift filter score from the distance and linear scores, and the candidates Stage 1 retains.
- `cascade` ([tts/hybrid_cascade.py](tts/hybrid_cascade.py)) — the four-stage hybrid verification for a drawn set of K candidates.

## Citation

If you find this project useful, please cite:

```bibtex
@inproceedings{latentsift2027han,
  title     = {LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents},
  author    = {Han, Yuning and Jin, Yangchenchen and Jandreau, Tyler and Sun, Jingwei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
}
```

## Acknowledgements

The agent scaffold, sandboxes and execution-based verification are based on [R2E-Gym](https://github.com/R2E-Gym/R2E-Gym), and the policy and EF verifier are the released [DeepSWE](https://huggingface.co/agentica-org/DeepSWE-Preview) models. We thank the authors for releasing their implementations and models.

## License

MIT ([LICENSE](LICENSE)). [generation/r2egym_patch/r2egym.patch](generation/r2egym_patch/r2egym.patch) changes R2E-Gym and is under R2E-Gym's Apache License 2.0 ([generation/r2egym_patch/LICENSE](generation/r2egym_patch/LICENSE)).
