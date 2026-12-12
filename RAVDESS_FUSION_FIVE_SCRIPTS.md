# RAVDESS mixed-actor fusion experiment: five-script guide

For a completed run, start at the step that matches your question. To compare the two explanation methods, run **5** before choosing `spatial-mean` in **3** or **4**.

| # | Script | When to use it |
|---|---|---|
| 1 | [run_ravdess_fusion_av_mixed_6fold.py](run_ravdess_fusion_av_mixed_6fold.py) | Train, test each epoch, and generate original explanations. |
| 2 | [analyze_ravdess_fusion_av.py](analyze_ravdess_fusion_av.py) | Plot training/test accuracy and compare original maps across testing conditions. |
| 3 | [overlay_ravdess_heatmaps.py](overlay_ravdess_heatmaps.py) | Display either explanation method on the trial's video input. |
| 4 | [cluster_ravdess_heatmaps.py](cluster_ravdess_heatmaps.py) | Learn two reference patterns and score each trial against them. |
| 5 | [retest_ravdess_fusion_channel_mean.py](retest_ravdess_fusion_channel_mean.py) | Load saved weights and generate explanations with gradients averaged over the spatial grid. |

## Set up the paths once

Use the project folder as your working directory and activate your existing conda environment. The commands below use PowerShell, including the PyCharm PowerShell terminal. Replace the example paths with yours. For an existing run, set `$run` to the folder containing `experiment.json` and `fold_01` through `fold_06`. For a new training run, choose an empty output folder.

```powershell
conda activate vai_emotion
$base = "C:/Users/sosc/Desktop/alex/visual_audio_emotion"
$run = "$base/HiCMAE_results/fusion_mixed_run"
$video = "$base/RAVDESS/videos"
$audio = "$base/RAVDESS/audio"
$checkpoint = "$base/HiCMAE_checkpoints/checkpoint-99.pth"
```

In a PyCharm **Run Configuration**, select the named Python script and paste only the arguments after its filename into **Parameters**. Replace PowerShell variables such as `$run` with the actual quoted paths in that field.

## 1. Train, test, and save original heatmaps

```powershell
python run_ravdess_fusion_av_mixed_6fold.py --video-root "$video" --audio-root "$audio" --checkpoint "$checkpoint" --output-dir "$run" --epochs 30 --batch-size 4 --fold-gpus 0 1 2 --save-checkpoint-epochs 1 30 --explain-each-epoch
```

The six folds hold out **trials** balanced across actors and emotions. Each GPU runs two folds. Training uses audiovisual input. Testing uses the same held-out trials under AV (both inputs), VO (video with white-noise audio), and AO (audio with a static neutral face).

Two options control different outputs:

| Option | What you get |
|---|---|
| `--explain-each-epoch` | Original signed heatmaps at every epoch. The final epoch's maps are always generated. |
| `--save-checkpoint-epochs 1 30` | Trained weights for later retesting. For a 30-epoch run, each fold stores epoch 1 in `epoch_001/model.pth` and epoch 30 in `final.pth`. |

Original explanations combine QKV from the trained multi-head model with the single-head retest loss gradient, retaining the gradient for each query and channel.

## 2. Analyze accuracy and cross-condition similarity

```powershell
python analyze_ravdess_fusion_av.py --run-dir "$run" --map-key signed
```

Run this on the original training folder after all six folds finish. It plots training and three-condition test accuracy by epoch, final accuracy by emotion and condition, and matched-trial AO–AV, VO–AV, and AO–VO heatmap similarities for available original-map epochs. Outputs are under `analysis/signed/`. Use `--map-key positive` for ReLU before similarity calculation. The accuracy summaries use fold means and SD. This script reads the training histories directly and uses original explanations.

## 3. Overlay heatmaps on video frames

```powershell
python overlay_ravdess_heatmaps.py --run-dir "$run" --epoch 1 30 --heatmap-source original --map-key positive
python overlay_ravdess_heatmaps.py --run-dir "$run" --epoch 1 30 --heatmap-source spatial-mean --map-key positive
```

Run the second command after step 5. Each trial produces eight overlays, one per tubelet, using the first of its two sampled input frames. Use `positive` for ReLU or `signed` to show negative and positive attribution. Original overlays go under `overlays/`; spatial-mean overlays go under `retest_spatial_mean/overlays/`.

## 4. Cluster heatmaps and score trials

```powershell
python cluster_ravdess_heatmaps.py --run-dir "$run" --epoch 1 30 --heatmap-source original --map-key positive
python cluster_ravdess_heatmaps.py --run-dir "$run" --epoch 1 30 --heatmap-source spatial-mean --map-key positive
```

Supply one epoch or two distinct epochs. With `1 30`, Euclidean K-means fits two centers on the unnormalized epoch-30 maps. The default `--map-key positive` applies ReLU before fitting. Use `--map-key signed` for the original signed values. For cosine scoring, the script independently min–max normalizes each map and each fitted center to [0, 1] and scores both epochs. The `cluster` column records Euclidean assignments, while `center_class` uses the sign of the trial cosine score. Each trial score is the weighted sum of the eight tubelet scores `(cos1 - cos2) / (cos1 + cos2)`. Each weight is the sum of positive values in that tubelet before min–max normalization divided by the total positive mass of all valid tubelets in the trial. `tubelets.csv` records `relu_sum` and `trial_weight`. Undefined scores and zero-mass maps get zero weight. Trials without valid maps have a missing score. Positive scores favor center 1. Each source fits its own centers.

Look under `analysis/all_heatmap_clusters/minmax_cosine_weighted/` for the original analysis and under `retest_spatial_mean/analysis/all_heatmap_clusters/minmax_cosine_weighted/` for the new analysis. The joint epoch folder contains center images and per-epoch trial CSVs, paired tests, similarity plots, and correct-trial-count plots. Corresponding figures share y-axis limits across the two epochs. To include negative attribution before min–max normalization, use `--map-key signed`. Weights always use positive mass.

## 5. Retest selected checkpoints using spatially averaged gradients

```powershell
python retest_ravdess_fusion_channel_mean.py --run-dir "$run" --epochs 1 30 --device cuda:0
```

Despite the historical filename, this script averages over **rows and columns within each tubelet**. For the 512-channel model, the gradient goes from `8 × 10 × 10 × 512` to `8 × 1 × 1 × 512`. The retest uses each fold's saved test trials and controls in all three conditions. Each trial archive contains `mean_gradient` (the signed channel weights) and `signed` (the resulting 8 × 10 × 10 heatmap). ReLU is a post-analysis choice.

All six folds run by default. Add `--folds 1` to try one fold first. To use steps 3 and 4 across the whole run, generate the selected epochs for all six folds. Earlier-epoch retest files go under `retest_spatial_mean/fold_01/epoch_001/` and final-epoch files under `retest_spatial_mean/fold_01/`, with the same layout for each fold. Pass the **original run folder** as `--run-dir` when selecting either heatmap source.

**Existing 30-epoch run with only `final.pth`:** use `--epochs 30` in step 5 and `--epoch 30` in steps 3 and 4 for spatial-mean results. Original epoch-1 heatmaps can still be overlaid or clustered if they were saved. Regenerating the epoch-1 gradient requires the epoch-1 weights.
