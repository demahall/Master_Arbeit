"""Paket-API für den evalParam.mat-Loader.

Re-exportiert die öffentlichen Namen aus eval_params.py (EvalParams-Dataclass
+ Loader) und frame_alignment.py (Holland .mat ↔ TIF-Frame-Mapping), damit
Konsumenten `from kaefigdynamik.io import EvalParams, build_frame_alignment, ...`
statt der Submodul-Pfade verwenden können.

Author: Danil Almahalli
Date: September 2026
"""
from .eval_params import EvalParams, CageEllipse, BearingInfo, LazyEdgeMasks, explore_mat
from .frame_alignment import build_frame_alignment, build_alignment_from_frame_nrs, get_valid_frames
