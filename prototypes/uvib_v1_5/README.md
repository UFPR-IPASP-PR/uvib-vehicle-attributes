# UVIBv1.5 - Detection and Classification Prototype

Experimental implementation of joint vehicle detection,
license plate detection, and vehicle attribute classification
using YOLO26s.

## Architectural strategies

- A (Superclass): joint detection and attribute encoding
  through nine detection classes.
- B (Shared): object detection and a shared attribute head.
- C (Individual): object detection and attribute-specific
  classification branches.

## Vehicle attributes

- Orientation: Front / Rear
- Suitability: Suitable / Unsuitable
- Color: Color / Non-Color

## Source files

- uvib_multitask.py: architectural implementation.
- uvib_data.py: data loading and preprocessing.
- train_uvib_optimized.py: model training and validation.
- evaluate_uvib_optimized.py: model evaluation.
- evaluate_uvib_cached.py: evaluation and prediction caching.
- evaluate_uvib_curves.py: diagnostic evaluation curves.

## Experimental setup

- Backbone: YOLO26s
- Image size: 640 x 640
- Batch size: 16
- Protocols: All, S2G, G2S, and CDS
- Random seeds: 42, 67, and 69

## Experimental environment

- Python 3.12.7
- PyTorch 2.12.0+cu130
- Ultralytics 8.4.202

## Status

Research prototype used in preliminary UVIBv1.5 experiments.
The implementation is subject to further refinement.

Datasets, annotations, trained weights, and cached
predictions are not included. Dataset preparation and
local path configuration are required before execution.
