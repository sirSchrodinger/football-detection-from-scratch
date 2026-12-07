"""Method 3: candidate boxes + a small CNN (docs/methods/m3_proposals_cnn.md).

windows.py   geometry windows: foot-point grid at the camera prior's size, three scales
blobs.py     method-1 foreground blobs re-anchored at their foot point with the prior (shadows, merges, fragments)
crops.py     64 x 32 crops with context and a fixed aspect, mip-level resampling, optional background difference
labels.py    IoU labels (>= 0.5 player, < 0.3 background, between ignored; occ 2 and ignore regions never
             background) and R-CNN / geometry box targets
model.py     the benchmarked crop classifier (23,826 parameters) + a box head on its spatial features
loss.py      2-class CE + smooth L1 on normalised deltas, or GIoU / DIoU through the decoding
detect.py    proposals -> crops -> CNN -> decode -> NMS
evaluate.py  course/eval AP as methods 2 and 4, bootstrap intervals, proposal recall
Tools: course/tools/m3_proposals.py, train_m3.py, eval_m3.py.
"""
