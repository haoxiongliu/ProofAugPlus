# ProofAugPlus

This repository contains the training and evaluation code for ProofAugPlus. The
paper is available on OpenReview:
[V0w5LmwWoD](https://openreview.net/forum?id=V0w5LmwWoD).

ProofAugPlus is built on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) and
adds proof-oriented reinforcement learning, Lean 4 verification rewards, and
ProofAug-based proof augmentation for formal theorem proving.

## Implementation map

The most important implementation entry points are:

- **PLPO**: implemented in `openrlhf/models/loss.py`.
  - `PolicyLoss` accepts `policy_loss_type="plpo"` and maps it to the sequence
    objective branch used by `osppo`.
  - The CLI flag is registered in `openrlhf/cli/train_ppo_ray.py` as
    `--policy_loss_type plpo`.
  - The loss is instantiated by the Ray actor trainer in
    `openrlhf/trainer/ray/ppo_actor.py`.
  - Typical usage: `--policy_loss_type plpo --ratio_type sum`.

- **Lean server integration**: implemented through `lean_reward_server.py` and
  `prover/lean/verifier.py`.
  - `lean_reward_server.py` exposes a FastAPI `/reward` endpoint.
  - `prover/lean/verifier.py` manages persistent Lean REPL workers and performs
    Lean 4 verification and ProofAug reconstruction.
  - `eval_pipeline.py` calls the same reward server during evaluation through
    `--lean_server_host` and `--lean_server_port`.

- **ProofAug integration**: adapted from
  [haoxiongliu/ProofAug](https://github.com/haoxiongliu/ProofAug).
  - `prover/lean/verifier.py` contains the core proof augmentation and
    reconstruction logic used after initial verification fails.
  - `examples/python/agent_func_proofaug.py` is the OpenRLHF agent/reward bridge:
    it sends model outputs to `lean_reward_server.py`, receives original and
    ProofAug-adjusted rewards, and can substitute ProofAug-reconstructed proof
    bodies back into the sampled response.
  - `openrlhf/trainer/ray/vllm_engine_async.py` loads
    `--proofaug_config_path`, calls the agent function during rollout, and
    supports conservative ProofAug replacement.
  - `configs/default.yaml` disables ProofAug substitution while still recording
    ProofAug rewards; `configs/conditioned.yaml` enables the ProofAugPlus
    conditioned/conservative pipeline.

## Preparation

Install Python dependencies under Python 3.12:

```bash
pip install -r requirements.txt
```

Install Lean 4.20.0, then compile the `lean-gym` and `lean-gym-repl` projects.
After that, start the Lean reward server:

```bash
python lean_reward_server.py
```

Prepare data from
[Goedel-Pset](https://huggingface.co/datasets/Goedel-LM/Goedel-Pset-v1). The
training data should follow the structure shown in `example.json`. Before
building the training split, exclude the examples in `datasets/pset_test.jsonl`.

In the examples below, replace:

- `foo_name/pset_sft_data` with your SFT dataset.
- `foo_name/pset_rl_data` with your RL prompt dataset.
- `foo_name/kimina_pset_sft_data` with the dataset repo where you upload the
  processed SFT data.

## SFT pipeline

Prepare SFT data:

```bash
python sft_data_pipeline.py \
   --dataset_name foo_name/pset_sft_data \
   --model_path AI-MO/Kimina-Prover-Distill-1.7B \
   --template_name kimina \
   --output_template_name dskpv2-non-cot \
   --output_dir ./results/sft_data/kimina1.7B-pset-messages \
   --sample_size 10000 \
   --remove_think \
   --upload_to_hf \
   --hf_repo_name foo_name/kimina_pset_sft_data \
   --gpu 4 \
   --gpu_memory_utilization 0.9
```

Run SFT to obtain the initial model for RL:

```bash
name=initial_model_for_rl
sft_args=(
   --module openrlhf.cli.train_sft
   --max_len 4096
   --dataset foo_name/kimina_pset_sft_data
   --input_key messages
   --apply_chat_template
   --train_batch_size 64
   --micro_train_batch_size 2
   --max_samples 500000
   --pretrain Qwen/Qwen2.5-1.5B-Instruct
   --save_path ./checkpoints/$name
   --ckpt_path ./checkpoints/ckpts/$name
   --save_hf_ckpt --save_steps 20
   --max_ckpt_num 20
   --logging_steps 1
   --eval_steps -1
   --zero_stage 2
   --max_epochs 1
   --packing_samples
   --bf16 --flash_attn
   --learning_rate 5e-6 --gradient_checkpointing
   --wandb_run_name $name
   --use_tensorboard ./logs/sft
)
deepspeed "${sft_args[@]}"
```

## RL pipeline

All RL variants use the OpenRLHF Ray PPO entry point:

```bash
python3 -m openrlhf.cli.train_ppo_ray "${train_args[@]}"
```

### GRPO/PPO baseline

```bash
export OPENRLHF_ASYNC_NUM_TASKS=32
n_samples=8 max_len=3072
recipe="default"
model="checkpoints/initial_model_for_rl"
input_key="non-cot-messages"
ds="foo_name/pset_rl_data"
loss_type="ppo" estimator="rloo"
kl=0.0 clip_low=0.2 clip_high=0.28 T=0.6
name="ppo-$estimator-$recipe-cl$clip_low-$clip_high"
save_steps=2 zero_stage=3

train_args=(
  --policy_loss_type $loss_type
  --ref_num_nodes 1 --ref_num_gpus_per_node 4
  --actor_num_nodes 1 --actor_num_gpus_per_node 4
  --vllm_num_engines 4 --vllm_tensor_parallel_size 1
  --vllm_gpu_memory_utilization 0.9 --adam_offload
  --vllm_sync_backend nccl --async_train
  --pretrain $model --colocate_actor_ref
  --proofaug_config_path configs/$recipe.yaml
  --agent_func_path ./examples/python/agent_func_proofaug.py
  --save_path ./checkpoints/$name
  --ckpt_path ./checkpoints/ckpts/$name/
  --load_checkpoint --max_ckpt_num 1
  --save_hf_ckpt --save_steps $save_steps
  --max_epochs 1 --num_episodes 1
  --n_samples_per_prompt $n_samples --enable_prefix_caching
  --micro_train_batch_size 1 --train_batch_size 64
  --micro_rollout_batch_size 1 --rollout_batch_size 64
  --ring_attn_size 1 --temperature $T
  --prompt_max_len 1024 --generate_max_len $max_len
  --actor_learning_rate 1e-6
  --init_kl_coef $kl --use_kl_loss --kl_estimator k3
  --eps_clip_low_high $clip_low $clip_high
  --lr_scheduler constant
  --advantage_estimator $estimator
  --prompt_data $ds
  --input_key $input_key --apply_chat_template
  --zero_stage $zero_stage
  --bf16 --flash_attn --gradient_checkpointing
  --packing_samples
  --wandb_run_name $name
  --use_tensorboard ./logs/tensorboard
  --entropy_loss_coef 0
)
python3 -m openrlhf.cli.train_ppo_ray "${train_args[@]}"
```

### PLPO

Use the baseline training command, but set `loss_type="plpo"` and pass
`--ratio_type`:

```bash
loss_type="plpo" ratio_type="sum"
```

Then add `--ratio_type $ratio_type` to `train_args`.

### ProofAugPlus

ProofAugPlus uses PLPO with the conditioned ProofAug config. Start from the
baseline command and change:

```bash
recipe="conditioned"
loss_type="plpo" ratio_type="sum"
```

Keep `--agent_func_path ./examples/python/agent_func_proofaug.py`, set
`--proofaug_config_path configs/$recipe.yaml`, and add
`--ratio_type $ratio_type`. The important difference is
`configs/conditioned.yaml`: it enables ProofAug, answer substitution, and
conservative replacement logic during rollout.

## Evaluation

Run the Lean reward server first, then launch evaluation jobs on spare GPUs. A
typical loop is:

```bash
seed=7
n=1
server_host=localhost
template="dskpv2-non-cot"
temp=0.6 max_len=4096
dataset="pset_test"

while true; do
   for name in checkpoints/ckpts/*; do
   name=$(basename $name)
   ckpt_root=checkpoints/ckpts/$name
   tgt_root=results/$dataset/$name
   for ckpt_dir in "$ckpt_root"/*/; do
      tag=$(basename $ckpt_dir)
      orig_dir=$tgt_root/$tag-n$n-$max_len-T$temp-s$seed-orig
      if [[ $tag == *_actor* || -e $orig_dir ]]; then
         continue
      fi
      if [ ! -f "$ckpt_dir/tokenizer.json" ]; then
         continue
      fi
      echo "Evaluating $orig_dir for pass@$n"
      eval_args=(
         -i datasets/$dataset.jsonl
         -m $ckpt_dir -o $orig_dir
         -n $n -g 1 -s test
         --gpu_memory_utilization 0.9
         --template_name $template
         --temperature $temp --seed $seed
         --max_model_len $max_len --estimate_max_tokens
         --step_timeout 120 --total_timeout 180
         --lean_server_host $server_host
      )
      python eval_pipeline.py "${eval_args[@]}"
   done
   done
   sleep 10
done
```

Summaries are written to `results/summary.log`.

## References

This repository is developed based on OpenRLHF.

- OpenRLHF: <https://github.com/OpenRLHF/OpenRLHF>
- ProofAug: <https://github.com/haoxiongliu/ProofAug>
- ProofAugPlus paper: <https://openreview.net/forum?id=V0w5LmwWoD>
