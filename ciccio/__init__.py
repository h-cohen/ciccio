"""Random-kernel features for task-incremental time-series classification.

Two training-free, exemplar-free branches over fixed random-kernel features
and closed-form heads, fused per sample:

    ciccio.features   random-kernel convolution, poolings, EMG / covariance blocks
    ciccio.branch_g   whitened bias-free MiniRocket MPV0 + per-class full GMM
    ciccio.branch_r   MiniRocket PPV/MPV + EMG blocks + ReLU lift + recursive ridge
    ciccio.fusion     per-sample z-score fusion (and rank fusion)
    ciccio.protocol   TSCIL task-incremental protocol and metrics
    ciccio.metrics    per-dataset means, confidence intervals and tables
"""

__version__ = "1.0.0"
