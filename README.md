# Socratic Tutor with PPO

Post-training Qwen2.5-0.5B-Instruct to guide AI/ML students with questions instead of giving away the answer. This project completes and evaluates a PPO-based RLHF pipeline on a Google Colab Tesla T4, using LoRA adapters, a learned preference reward, and a separate critic.

**Recorded result:** the composite score increased from **35.9 to 45.6** on 60 practice questions, and leakage fell from **43.3% to 15.0%**. The tutor also stopped asking questions. The experiment documents both the measured improvement and the reward-design failure behind it.

[View the executed notebook](socratic_tutor_ppo.ipynb) · [Recorded metrics](results/baseline_metrics.json)

## Approach

1. Audit supplied preference pairs with an answer-keyphrase leakage rule.
2. Train a scalar reward model with Bradley–Terry loss on chosen/rejected conversations.
3. Sample replies from the tutor, apply token-level reference-policy adjustments, and add the learned score at the end.
4. Calculate generalized advantage estimates and train policy and critic adapters with clipped PPO and value losses.
5. Evaluate with fixed greedy decoding, a separate 7B judge, leakage checks, and an embedding-based topic check.

The policy is updated with PPO only. The neutral system prompt stays fixed. The evaluation judge is used only after training.

## Results

One run, seed 0, evaluated on the first 60 held-out SocraticBench questions:

| Metric | Starting model | After PPO |
| --- | ---: | ---: |
| Composite score | 35.9 | **45.6** |
| Judge score, 0–100 | 63.3 | 53.7 |
| Answer leakage | 43.3% | **15.0%** |
| On-topic rate | 100% | 100% |
| Replies containing a question mark | 23.3% | **0.0%** |
| Mean reply length, characters | 1,285.8 | 243.8 |
| Mean reward-model score | -1.507 | +1.489 |

```text
composite score = judge × (1 − leak rate) × on-topic rate
```

The question-mark metric is a behavioral check, not a measure of question quality. Scores and judge values above retain the precision of the original printed outputs; the exported JSON identifies available precision.

The reward model reached **100% preference accuracy on 100 validation pairs**, but assigned high scores to generic and rude replies in separate probes. During PPO, the model learned to produce shorter replies that satisfied the learned reward more readily, without developing the intended question-asking behavior. A saved example also contains a factual error about L2 regularization. These observations illustrate why reward-model accuracy and composite metrics need qualitative checks.

The higher composite score is driven by lower measured leakage. It does not establish improved teaching or student learning. These are single-seed practice results; the reserved 155-question split was not evaluated.

### Recorded training curves

![Reward-model preference loss and batch ranking accuracy](assets/reward_model_training.png)

![PPO terminal score, sampled reference KL estimate, leakage, and reply length](assets/ppo_training.png)

Both figures are extracted unchanged from the executed notebook. The training field named `rm_score` includes the missing-end penalty; held-out reward-model scores are reported separately above.

## Run in Colab

1. Upload [socratic_tutor_ppo.ipynb](socratic_tutor_ppo.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order. Keep `QUICK=False` for the recorded training budget; `QUICK=True` is a smoke run with smaller budgets.
4. The last code cell writes the policy adapter, tokenizer, metrics, history, and generated replies under `artifacts/ppo_baseline_seed0/`.

The notebook downloads public model checkpoints and the upstream datasets automatically. The `grpo.jsonl` filename comes from the source dataset; this experiment uses those prompts for PPO. The 1,220 preference pairs are split into 1,120 training pairs and 100 validation pairs. Evaluation questions are excluded from training.

Start a fresh runtime for another experiment so the policy, adapters, critic, and optimizer begin from the intended initialization. Running the training cell again on the existing models continues training.

### Configuration and environment

| Setting | Recorded value |
| --- | --- |
| Starting model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Reward model | Qwen2.5-0.5B with scalar score head and LoRA |
| Evaluation judge | `Qwen/Qwen2.5-7B-Instruct`, 4-bit |
| Topic encoder | `sentence-transformers/all-MiniLM-L6-v2` |
| LoRA rank / alpha | 16 / 32 |
| Reward-model updates / learning rate | 200 / `1e-5` |
| Effective reward-model batch | 8 preference pairs |
| PPO iterations / prompts / epochs | 60 / 8 / 2 |
| PPO minibatch / learning rate | 4 / `1e-4` |
| KL coefficient / clipping range | 0.05 / 0.2 |
| Gamma / GAE lambda | 1.0 / 0.95 |
| Maximum training reply length | 200 tokens |
| GPU / model dtype | Tesla T4, 15.6 GB / float32 |

The saved run used **Transformers 4.57.6, PEFT 0.22.0, and PyTorch 2.14.1+cu130**. The install cell pins the two recorded Hugging Face package versions. Colab supplies PyTorch and the GPU driver; the complete transitive environment is not locked. Download widgets and installation warnings were removed for readability, while meaningful outputs and plots were retained.

Training logs report **24.2 minutes for the reward model** and **14.8 minutes for PPO**. The interactive notebook reported 156.3 elapsed minutes including time between cells. A fresh uninterrupted end-to-end runtime was not measured during this cleanup.

## Implementation scope

This is an adaptation of the [Vizuara AI Labs guided Socratic Tutor notebook](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources/blob/main/phase-2/socratic-alignment/Socratic_Tutor_PPO.ipynb). The project work completed five numerical components—leakage aggregation, preference loss, per-token reward construction, masked GAE, and clipped PPO policy loss—and ran the supplied baseline on a T4. The repository presents the completed implementation, recorded evaluation, and analysis of the resulting behavior.

The upstream project supplies the dataset, model setup, training scaffold, probes, and evaluation protocol. The source notebook's system prompt, training configuration, reward function, and scoring logic are retained. Exercise prompts and duplicate hidden solution cells have been replaced with method documentation. Additional reward-shaping or hard-negative experiments are future work, not reported results.

## Files

```text
socratic_tutor_ppo.ipynb       Completed notebook with recorded outputs
assets/                       Original training plots
results/baseline_metrics.json Metrics transcribed from saved outputs
requirements-colab.txt        Recorded Hugging Face versions and notebook dependencies
ATTRIBUTION.md                Source and adaptation details
```

The original downloaded notebook is preserved locally as `Apoorv_Socratic_Tutor_PPO.ipynb` and excluded by `.gitignore`. Model checkpoints, downloaded datasets, generated artifacts, and credentials are also excluded. No trained adapter weights are bundled with this presentation copy.

## Attribution

Based on [Socratic Alignment of Small Language Models](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources/tree/main/phase-2/socratic-alignment), Vizuara AI Labs, RL in Production, Cohort 2026. The upstream repository describes its material as [MIT licensed](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources#license). See [ATTRIBUTION.md](ATTRIBUTION.md) for the source notebook and modification summary.
