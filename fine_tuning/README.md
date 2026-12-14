# QLoRA text-generation pilot

The base is `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The experiment uses 4-bit NF4 with double quantization and a LoRA adapter with rank 16, alpha 32, and dropout 0.05. The logged Kaggle Tesla T4 run used three epochs and 63 optimizer steps in 332.39 seconds. [Training configuration](results/experiment.json) · [Training metrics](results/training_metrics.json) · [Loss curve](results/loss.png)

The target is a structured answer from provided documentary evidence. Each claim has a text field, a source ID, and an exact quotation. The adapted model handles text generation. The standard Ollama vision model remains responsible for image handling.

## Reproduce the study

1. Obtain the authorized mixed source data from the project owner. Keep `corpus/sources_documentaires.json` and the `dataset/` JSONL splits local. The corpus provenance explains the course and Ceph restrictions. [Corpus provenance](corpus/PROVENANCE.md)
2. From the repository root, run `py -3.12 .\fine_tuning\prepare_dataset.py --check` to validate the bundled local experiment inputs when present. The pinned experiment used a 168 / 36 / 36 document-group split.
3. Create a private Kaggle dataset with the three JSONL files and `statistics.json`. Open the [training notebook](notebooks/MaintiDoc_QLoRA_Kaggle.ipynb), attach the data, and run `RUN_MODE = "prepare"` for preflight. Run `smoke`, then `train`, on a GPU when reproducing the experiment. Preserve the final adapter, checkpoints and evaluation artifacts.
4. Attach a private Kaggle input containing `final_adapter/`. Open the [export notebook](notebooks/MaintiDoc_Export_GGUF_Kaggle.ipynb). Run the preflight first, then enable export. It reloads the exact base revision in FP16, merges the adapter, converts through llama.cpp, and quantizes to GGUF Q4_K_M with the Qwen chat template.

## Import the GGUF locally

Put the GGUF export, its manifest, and the supplied `Modelfile` together outside the Git working directory. The name expected by the recipe is `maintidoc-finetuned-Q4_K_M.gguf`. In that folder, verify the downloaded run against its own manifest and import it in Ollama.

```powershell
$manifest = Get-Content -Raw -LiteralPath '.\export.json' | ConvertFrom-Json
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path '.' $manifest.gguf)).Hash
if ($hash -ne $manifest.gguf_sha256) { throw 'GGUF checksum mismatch.' }
ollama create maintidoc-finetuned -f .\Modelfile
ollama list
```

The [pilot export manifest](export/export.json) records the original file's hash, base and llama.cpp revisions, adapter hash and template hash. Run the import only when installing a model from an authorized local GGUF.

## Interpret the results

On 36 held-out examples with context, the adapted model reached 100% JSON and schema validity, 75% correct statuses, 93.33% citation integrity, and 81.25% gold-source coverage. Status accuracy was 18/18 on JASPE and 3/6 in each of the SAN, Ceph OSD and Ceph Administration groups. The evaluation compares four base or adapter and context conditions. It does not quantify end-to-end retrieval, image analysis, or the effect of GGUF quantization. A human review is still needed to assess factual support and omissions. [Recorded evaluation metrics](results/evaluation_metrics.json)
