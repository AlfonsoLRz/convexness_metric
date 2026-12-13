# Convexness metric (Asafi et al., 2023)

Metric for measuring how convex a 3D mesh is, implementing *Weak Convex Decomposition by Lines-of-sight* (Asafi et al., 2013).

Code adapted from [Matlab repository](https://viewer.mathworks.com/?viewer=plain_code&url=https%3A%2F%2Fkr.mathworks.com%2Fmatlabcentral%2Fmlc-downloads%2Fdownloads%2F13ce9176-c8c3-4630-8af0-368ff592f3ea%2F1706594652%2Ffiles%2Fmesh%2Fconvexness.m&embed=web).

<p align="center">
  <img src="media/summary.png" alt="Line-of-sight convexness comparison across Utah Teapot, Stanford Bunny, Ganesha, and Stanford Dragon" width="100%" />
</p>

## Used in

This implementation was used to evaluate fragment convexity in [*Generating implicit object fragment datasets for machine learning*](https://doi.org/10.1016/j.cag.2024.104104) (Computers & Graphics, 2024). Code and dataset: [VoxelFragmentML](https://github.com/AlfonsoLRz/VoxelFragmentML) ([project page](https://alfonsolrz.github.io/VoxelFragmentML/)).

## Path-traced comparison

Side-by-side Mitsuba 3 path-traced renders of PBRT models (Ganesha and the Stanford Dragon) alongside their per-sample line-of-sight convexness fields:

<p align="center">
  <img src="media/pbrt_teaser.png" alt="PBRT input meshes compared against line-of-sight convexness fields" width="90%" />
</p>

## Files

- `convexness/convexness.py`: `trimesh`-based line-of-sight convexness implementation (`measure_convexness`).
- `convexness/rendering.py`: Mitsuba 3 studio path-tracing helpers (`render_points`).
- `convexness/generate_figures.py`: GPU-accelerated Mitsuba 3 convexness evaluation and figure generation script.
- `convexness/test_convexness.py`: Example script for running `measure_convexness` and `render_points`.
