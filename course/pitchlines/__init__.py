"""The product's pitch-line role network (train/pitchlines, PyTorch) ported to course/: NumPy/CuPy only,
every backward hand-derived and gradient-checked (tests/test_pitchlines.py).

    layers.py   LeanConv2d (full-resolution convolution), bilinear Resize, AdaptiveAvgPool2d, concat/split
    model.py    PitchLineNet wired by hand; PyTorch key names for cross-checks
    loss.py     class-weighted cross-entropy with ignore + soft Dice over the line roles; IoU
    data.py     the .npz data (data_tools/export_pitchlines.py) and train.py's augmentation in NumPy/CuPy
    infer.py    probability maps with the mirror-image average (evaluate.py's predict)
"""
