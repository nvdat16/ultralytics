---
comments: true
description: Master knowledge distillation for Ultralytics YOLO to optimize student model performance with a teacher model.
keywords: knowledge distillation, YOLO, Ultralytics, object detection, machine learning, computer vision, distill_model, teacher model, student model
---

# Knowledge Distillation

## Quickstart

Train a smaller student model with guidance from a larger teacher model by adding the `distill_model` argument:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=100, distill_model="yolo26s.pt")
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=100 distill_model=yolo26s.pt
        ```

## What is Knowledge Distillation?

[Knowledge distillation](https://www.ultralytics.com/glossary/knowledge-distillation) transfers knowledge from a large, accurate **teacher model** to a smaller **student model**. The student learns to mimic the teacher's internal feature representations, often achieving better accuracy than training from scratch.

![Knowledge distillation workflow image](https://cdn.ul.run/i/69daf2d70527cec60e3c29bfb262839f.avif)

**Use distillation when:**

- You need a smaller, faster model for deployment
- You have a high-accuracy teacher model trained on the same data
- You want better accuracy than standard training provides

!!! note

    Knowledge distillation is implemented for **detect**, **segment**, **pose**, and **obb** tasks. Only **detect** has been experimentally verified for accuracy improvements for now.

## Performance

Knowledge distillation improves student [mAP](yolo-performance-metrics.md) across the entire YOLO26 family on [COCO](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml), with no added inference cost. The table below compares the standard YOLO26 models (baseline) against the same models trained with distillation from their recommended teacher.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val<br>50-95</sup><br>baseline | mAP<sup>val<br>50-95</sup><br>distilled | mAP<sup>val<br>50-95 (e2e)</sup><br>baseline | mAP<sup>val<br>50-95 (e2e)</sup><br>distilled |
| ---------------------------------------------------------------------- | --------------------------- | -------------------------------------- | --------------------------------------- | -------------------------------------------- | --------------------------------------------- |
| [YOLO26n-distill](https://platform.ultralytics.com/ultralytics/yolo26) | 640                         | 40.9                                   | **41.5**                                | 40.1                                         | **40.9**                                      |
| [YOLO26s-distill](https://platform.ultralytics.com/ultralytics/yolo26) | 640                         | 48.6                                   | **49.2**                                | 47.8                                         | **48.6**                                      |
| [YOLO26m-distill](https://platform.ultralytics.com/ultralytics/yolo26) | 640                         | 53.1                                   | **53.9**                                | 52.5                                         | **53.3**                                      |
| [YOLO26l-distill](https://platform.ultralytics.com/ultralytics/yolo26) | 640                         | 55.0                                   | **56.0**                                | 54.4                                         | **55.5**                                      |
| [YOLO26x-distill](https://platform.ultralytics.com/ultralytics/yolo26) | 640                         | 57.5                                   | **57.9**                                | 56.9                                         | **57.4**                                      |

- **mAP<sup>val</sup>** values are for single-model single-scale on the [COCO val2017](https://cocodataset.org/) dataset. <br>Reproduce a distilled row with `yolo val detect model=yolo26n-distill.pt data=coco.yaml device=0`; add `nms=False` for the e2e column.
- **e2e** values use the NMS-free inference path (`nms=False`); non-e2e values use default NMS post-processing (`nms=None`). See [End-to-End Detection](end2end-detection.md) for details.

## Prerequisites

Before you begin, ensure you meet the following requirements:

- **Trained teacher model**: a `.pt` checkpoint from the same YOLO family as the student.
- **Matching task**: use a teacher for the same task as the student and train it on relevant data.
- **GPU resources**: enough memory to hold both models; the teacher runs forward-only without gradients or optimizer state.

### Recommended Model Pairs

| Student      | Recommended Teacher |
| ------------ | ------------------- |
| `yolo26n.pt` | `yolo26s.pt`        |
| `yolo26s.pt` | `yolo26m.pt`        |
| `yolo26m.pt` | `yolo26x.pt`        |
| `yolo26l.pt` | `yolo26x.pt`        |

Cross-family distillation (e.g., YOLO11 teacher with YOLO26 student) is **not supported**.

## Key Parameters

| Parameter       | Type    | Default | Description                                                                                                        |
| --------------- | ------- | ------- | ------------------------------------------------------------------------------------------------------------------ |
| `distill_model` | `str`   | `None`  | Path to the teacher model file (e.g., `yolo26x.pt`). Setting this enables knowledge distillation.                  |
| `dis`           | `float` | `6.0`   | Distillation loss weight. Controls how much the distillation loss contributes to the total training loss.          |
| `distill_loss`  | `str`   | `'sl2'` | Distillation loss: `'sl2'` (score-weighted L2) or `'diffkd'` (see [DiffKD](#diffkd-diffusion-based-distillation)). |

## How It Works

1. The **teacher model** remains frozen in `eval` mode and runs inference on each batch
2. The **student model** trains with standard task losses plus distillation guidance
3. Features are extracted from both models at the three neck layers that feed the Detect-family head
4. A projector of two **1×1 convolutions with ReLU** aligns each student feature map to the teacher's channels
5. A **score-weighted L2 loss** compares projected student features with teacher features, weighted by the teacher's classification confidence
6. The distillation loss combines with standard losses using the `dis` weight

```mermaid
flowchart TD
    A([Image batch]) --> T[Teacher]
    A --> S[Student]
    S --> P[Projector]
    T --> L[Score-weighted L2 loss]
    P --> L
    S -->|task losses| W[Total loss]
    L -->|× dis| W
    W --> B([Update student, projector])
```

## Task Support

The distillation implementation extracts features from the three neck layers that feed the model's Detect-family head. Because the **segment**, **pose**, and **obb** heads inherit from the same `Detect` architecture, distillation is technically compatible with those tasks as well.

Classification, semantic segmentation, depth estimation, and RT-DETR do not use a compatible Detect-family head and are not supported.

!!! warning

    Only **detect** has been experimentally benchmarked and verified. You can run distillation for **segment**, **pose**, or **obb**, but accuracy improvements for those tasks are not yet validated.

!!! example "Knowledge Distillation for Other Tasks"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Segment
        model = YOLO("yolo26n-seg.pt")
        model.train(data="coco8-seg.yaml", epochs=100, distill_model="yolo26s-seg.pt")

        # Pose
        model = YOLO("yolo26n-pose.pt")
        model.train(data="coco8-pose.yaml", epochs=100, distill_model="yolo26s-pose.pt")

        # OBB
        model = YOLO("yolo26n-obb.pt")
        model.train(data="dota8.yaml", epochs=100, distill_model="yolo26s-obb.pt")
        ```

    === "CLI"

        ```bash
        # Segment
        yolo segment train model=yolo26n-seg.pt data=coco8-seg.yaml epochs=100 distill_model=yolo26s-seg.pt

        # Pose
        yolo pose train model=yolo26n-pose.pt data=coco8-pose.yaml epochs=100 distill_model=yolo26s-pose.pt

        # OBB
        yolo obb train model=yolo26n-obb.pt data=dota8.yaml epochs=100 distill_model=yolo26s-obb.pt
        ```

## Training

### Basic Training

Training with distillation is identical to standard training. Provide the `distill_model` path to enable it:

!!! example "Knowledge Distillation Training"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a student model
        student = YOLO("yolo26m.pt")

        # Train with knowledge distillation from a larger teacher model
        results = student.train(data="coco8.yaml", epochs=100, distill_model="yolo26x.pt")
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26m.pt data=coco8.yaml epochs=100 distill_model=yolo26x.pt
        ```

### Adjusting the Distillation Loss Weight

The `dis` parameter (default: `6.0`) controls distillation loss contribution:

!!! example "Custom Distillation Weight"

    === "Python"

        ```python
        from ultralytics import YOLO

        student = YOLO("yolo26n.pt")
        results = student.train(data="coco8.yaml", epochs=100, distill_model="yolo26s.pt", dis=10.0)
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26n.pt data=coco8.yaml epochs=100 distill_model=yolo26s.pt dis=10.0
        ```

### DiffKD (Diffusion-Based Distillation)

Set `distill_loss="diffkd"` to replace the projector and score-weighted L2 loss with [DiffKD](https://arxiv.org/abs/2305.15712) at each neck level:

1. A light diffusion model learns to predict the noise added to teacher features
2. Teacher features wider than the student are compressed by a 1×1 autoencoder trained with a reconstruction loss
3. The student feature is aligned to the teacher channels, partially noised by a learned signal ratio, and denoised with 5 DDIM steps
4. The denoised student feature is matched to the teacher feature with an MSE loss

The `dis` default of `6.0` is tuned for `'sl2'`. DiffKD losses have a different scale, so set `dis` from the logged losses:

1. Train 1 epoch with `dis=1.0` and read `dis_loss` (the DiffKD loss) and the sum of the task losses (`box_loss + cls_loss + dfl_loss`, or `l1_loss` for end-to-end heads). Both are logged on the same per-image scale.
2. Set `dis ≈ task loss / dis_loss`, so the distillation loss starts at about the size of the task loss, then sweep e.g. `0.5×`, `1×` and `2×` that value.
3. Avoid much larger values: gradients of the student and the DiffKD modules share one norm clip, so a dominant distillation loss also shrinks the task-loss gradients.

!!! example "DiffKD Distillation"

    === "Python"

        ```python
        from ultralytics import YOLO

        student = YOLO("yolo26n.pt")
        results = student.train(data="coco8.yaml", epochs=100, distill_model="yolo26s.pt", distill_loss="diffkd", dis=1.0)
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26n.pt data=coco8.yaml epochs=100 distill_model=yolo26s.pt distill_loss=diffkd dis=1.0
        ```

### Image Enhancement Teachers

An image enhancement model, such as the low-light enhancer [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer), can teach a detector to see through degraded inputs. Describe the teacher in a YAML file and pass it as `distill_model` with `distill_loss="diffkd"`:

```yaml
type: ultralytics.nn.retinexformer.RetinexFormer # import path of the teacher model class
args: { in_channels: 3, out_channels: 3, n_feat: 40, stage: 1, num_blocks: [1, 2, 2] } # LOL-v2-real configuration
weights: LOL_v2_real.pth # state dict, raw or under a BasicSR 'params' / 'params_ema' or 'state_dict' key
imgsz: 320 # optional teacher input size; omit to feed the student batch as is
layers: # [teacher module name, student layer index, optional loss weight (default 1.0)]
    - [body.0.denoiser.encoder_layers.0.0, 4, 1.0] # 40 ch → YOLO26 backbone P3
    - [body.0.denoiser.encoder_layers.1.0, 6, 1.25] # 80 ch → YOLO26 backbone P4
    - [body.0.denoiser.bottleneck, 10, 1.5] # 160 ch → YOLO26 backbone P5
# darkness_weight: residual # optional spatial loss weight from the LCE, see below
# light_condition: residual # optional light condition of the KD-Diffusion denoiser, see below
```

!!! example "Distill a Low-Light Enhancer into YOLO"

    === "Python"

        ```python
        from ultralytics import YOLO

        student = YOLO("yolo26n.pt")
        results = student.train(
            data="exdark.yaml", epochs=100, distill_model="retinexformer-lol.yaml", distill_loss="diffkd", dis=0.1
        )
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26n.pt data=exdark.yaml epochs=100 distill_model=retinexformer-lol.yaml distill_loss=diffkd dis=0.1
        ```

Any importable model class works as `type`. Its input is the RGB image batch in `[0, 1]`, and teacher features are average-pooled to the grid of the paired student layer. Print `dict(model.named_modules())` to list module names. Enhancement teachers have no detection scores, so `'sl2'` is not supported for them.

### Light Condition Encoder (LCE)

For low-light data, the student can carry a Light Condition Encoder adapted from [Salience-DETR](https://arxiv.org/abs/2403.16131). It predicts an illumination map `L` in `[0, 1]` from the input image and FiLM-modulates the outputs of selected layers by the darkness `1 - L`. Enable it with an `lce` section in a copy of the student model YAML (e.g. `yolo26n-lce.yaml` from `yolo26.yaml`):

```yaml
lce:
    layers: [4, 6, 10] # layers whose outputs are modulated (not 0, which computes L)
    hidden: 32 # optional LCE width
    film_hidden: 16 # optional FiLM width
    downsample: 4 # optional average-pooling factor of the image fed to the LCE
    gain: 1.0 # optional weight of lce_loss, the L1 loss between L and the image luminance
```

The modulation is an identity at initialization and keeps the original parameter names, so pretrained weights load unchanged and the LCE learns from scratch. The LCE stays in the trained model for inference and export, and its loss is logged as `lce_loss`:

!!! example "Train a Student with an LCE"

    === "Python"

        ```python
        from ultralytics import YOLO

        student = YOLO("yolo26n-lce.yaml")
        results = student.train(
            data="exdark.yaml",
            epochs=100,
            pretrained="yolo26n.pt",
            distill_model="retinexformer-lol.yaml",
            distill_loss="diffkd",
            dis=0.1,
        )
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26n-lce.yaml pretrained=yolo26n.pt data=exdark.yaml epochs=100 distill_model=retinexformer-lol.yaml distill_loss=diffkd dis=0.1
        ```

The enhancement teacher YAML can use the illumination maps of the input image (`L`) and of the teacher-enhanced image (`L_enh`), both predicted by the LCE:

- `darkness_weight` weights the DiffKD feature loss spatially, normalized to a mean of 1: `darkness` uses `1 - L` to emphasize dark regions, `residual` uses the illumination gained by the enhancement, `max(L_enh - L, 0)`.
- `light_condition` fuses `L` and `L_enh` into a condition of the KD-Diffusion denoiser, added to its input through a zero-initialized projection: `residual` (`max(L_enh - L, 0)`), `diff` (`|L_enh - L|`), `add` (`L + L_enh`), `concat` (`[L, L_enh]`) or `both` (`[L, L_enh, residual]`).

If the student has an `lce` section, its LCE (with FiLM) is used and kept in the trained model. Otherwise distillation trains a separate LCE on the image luminance, logged as `lce_loss` and dropped from the saved model, so the deployed detector is unchanged. Configure it with an optional `lce` section in the teacher YAML (`hidden`, `downsample`, `gain`).

### Resuming Distillation Training

Distillation training supports resuming from checkpoints. The teacher model is rebuilt automatically from the `distill_model` path recorded in the checkpoint:

!!! example "Resume Distillation Training"

    === "Python"

        ```python
        from ultralytics import YOLO

        student = YOLO("runs/detect/train/weights/last.pt")
        results = student.train(resume=True)
        ```

    === "CLI"

        ```bash
        yolo detect train resume model=runs/detect/train/weights/last.pt
        ```

## Training Output

When distillation is enabled, an additional `dis_loss` column appears in training logs:

```text
      Epoch    GPU_mem   box_loss   cls_loss    l1_loss   dis_loss  Instances       Size
      1/80      46.2G      1.566      5.404    0.003249      6.658        231        640
```

The exported model contains **only the student weights**—file size and inference speed match a normally trained student model.

## FAQ

### Why is my distillation loss not decreasing?

- Verify teacher and student are from the **same YOLO generation**
- Confirm `distill_model` path is correct and the file loads
- Try increasing `dis` if the loss value is very small
- Ensure the teacher model is trained on the **same dataset**

### How does distillation differ from standard training?

Add the `distill_model` parameter—everything else works identically. An extra distillation loss computes during training, but the saved model is a standard YOLO model with no overhead.

### Does knowledge distillation slow down training?

Yes. The teacher adds a forward pass for every batch, so the time and memory overhead depend on the teacher/student pair. The teacher runs in `eval` mode without gradients or optimizer state.

### Which tasks and models are supported?

Knowledge distillation works with **detect**, **segment**, **pose**, and **obb** tasks because it distills features from the three neck layers that feed the Detect-family head. **Classify**, **semantic**, **depth**, and RT-DETR are not supported.

Only **detect** has been experimentally verified for accuracy improvements. Segment, pose, and obb are technically compatible but not yet benchmarked.

The teacher and student must belong to the **same YOLO family** (e.g., YOLOv8, YOLO11, or YOLO26). Cross-family distillation (e.g., a YOLO11 teacher with a YOLO26 student) is not supported.
