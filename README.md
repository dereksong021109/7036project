# FOMC monetary policy stance: dovish / hawkish / neutral

MFIN7036 pilot project. We classify FOMC communication sentences into **dovish**, **hawkish**, or **neutral** monetary policy stance, then compare a lexical baseline, two fine-tuned small language models, and an API model on the same held-out 2020-2022 test set.

The main experiment notebook is [FOMC_Stance_Pilot.ipynb](FOMC_Stance_Pilot.ipynb). Open it in Colab with a **T4 GPU** and run all cells. No Drive mount, Hugging Face token, or API key is required.

## Data

- Source: [gtfintechlab/fomc_communication](https://huggingface.co/datasets/gtfintechlab/fomc_communication), pinned to revision `6b0283f55f0005a6d38d49f271d795c21fccc1a3`.
- Paper: Shah, Paturi & Chava (ACL 2023), *Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis*, CC BY-NC 4.0.
- Local copies of the two published CSVs are in [data/raw](data/raw).
- Rebuilt time split: **1996-2015 train**, **2016-2019 validation**, **2020-2022 test**, with exact duplicate sentences removed (first occurrence kept). Label codes are `0` dovish, `1` hawkish, `2` neutral.

## Files

- `FOMC_Stance_Pilot.ipynb` - data collection, cleaning, baselines, Qwen 7B LoRA, Llama 3.1 8B LoRA, and held-out evaluation.
- `data/raw/train.csv`, `data/raw/test.csv` - pinned public source CSVs.
- `fomc_outputs/` - split audit, label counts, and the label-mix figure.
- `deepseek/` - DeepSeek V4 Flash zero-shot predictions and metrics on the same test set.
- `FOMC_小组项目进度报告.docx` - Chinese progress report for the group.

## Results on the 459-sentence test set

| Model | Macro F1 | Accuracy |
| --- | --- | --- |
| Majority | 0.2369 | 0.5512 |
| TF-IDF (matched 96-row pilot) | 0.4074 | 0.4379 |
| TF-IDF (full train) | 0.5534 | 0.6078 |
| Qwen2.5-7B-Instruct zero-shot | 0.6149 | 0.6580 |
| Qwen2.5-7B-Instruct LoRA | 0.6025 | 0.6383 |
| Llama 3.1 8B zero-shot | 0.4298 | 0.6166 |
| Llama 3.1 8B LoRA | 0.6391 | 0.6710 |
| DeepSeek V4 Flash zero-shot | 0.6150 | 0.6863 |

The fine-tuning pilots use the same 96 training examples, 72 validation examples, A/B/C instruction prompt, two-epoch budget, and validation macro F1 checkpoint rule. Results are from one seed and one historical test window, so treat them as exploratory.

## Reproducing

1. Open `FOMC_Stance_Pilot.ipynb` in Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run all cells. The 7B/8B checkpoints are several GB and download once.

The notebook also supports a 4-bit MLX LoRA run on Apple Silicon with `FOMC_BACKEND=mlx`. MLX uses a different quantizer, so treat that run as a separate experiment.

## Notes

- Model base weights and LoRA adapters are not stored here; the notebook regenerates the adapters from the pinned checkpoints.
- No API keys or secrets are included.

## License & attribution

- **Data**: [gtfintechlab/fomc_communication](https://huggingface.co/datasets/gtfintechlab/fomc_communication) is published under CC BY-NC 4.0. Please cite Shah, Paturi & Chava (2023), *Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis*, ACL.
- **Models**: Qwen2.5-7B-Instruct is Apache 2.0. Llama 3.1 8B is subject to the Meta Llama Community License; the NF4 checkpoint is an Unsloth conversion.
- **Code**: the code in this repository is a course project. No open-source license has been chosen yet, so ask the group before reusing it.
