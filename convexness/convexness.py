import itertools
import math
import numpy as np
import scipy
import tqdm
import trimesh


def measure_convexness(mesh, num_samples, n_ray_splits=10):
    # samples n points from the mesh
    samples, face_id = mesh.sample(num_samples, return_index=True)

    # compute the barycentric coordinates of each sample
    barycentric_cd = trimesh.triangles.points_to_barycentric(triangles=mesh.triangles[face_id], points=samples)

    # interpolate vertex normals from barycentric coordinates
    interpolated_normal = trimesh.unitize(
        (mesh.vertex_normals[mesh.faces[face_id]] * barycentric_cd.reshape((-1, 3, 1))).sum(axis=1)
    )

    # push points a bit inwards according to the bounding box
    max_p, min_p = np.max(samples, axis=0), np.min(samples, axis=0)
    bounding_box_diagonal = np.linalg.norm(max_p - min_p)
    pushed_samples = samples - interpolated_normal * bounding_box_diagonal * 1e-4

    # detect which ones are inside
    inside = mesh.contains(pushed_samples)

    # filter out the ones that are outside
    pushed_samples = pushed_samples[inside]
    n_pts = pushed_samples.shape[0]
    if n_pts < 2:
        return pushed_samples, np.zeros(n_pts, dtype=np.float32), 0.0

    # shoot rays for all pairs (i < j)
    permutations = np.array(list(itertools.combinations(range(n_pts), 2)), dtype=np.int64)
    diff = pushed_samples[permutations[:, 1]] - pushed_samples[permutations[:, 0]]
    segment_lengths = np.linalg.norm(diff, axis=1)
    valid_pairs = segment_lengths > 0
    permutations = permutations[valid_pairs]
    segment_lengths = segment_lengths[valid_pairs]
    direction = diff[valid_pairs] / segment_lengths[:, None]

    # split in n iterations
    convexity = 0.0
    n, n_rays = n_ray_splits, 0
    split_size = math.ceil(direction.shape[0] / n)

    # per-point line-of-sight accumulators
    free_lines_of_sight = np.zeros(n_pts, dtype=np.float32)
    n_lines_of_sight = np.zeros(n_pts, dtype=int)
    epsilon = 1e-6 * bounding_box_diagonal

    for i in tqdm.tqdm(range(n)):
        start = i * split_size
        end = min((i + 1) * split_size, direction.shape[0])
        if start >= end:
            break

        current_permutations = permutations[start:end]
        current_lengths = segment_lengths[start:end]
        ray_origins = pushed_samples[current_permutations[:, 0]]
        ray_directions = direction[start:end]
        locations, index_ray, _ = mesh.ray.intersects_location(
            ray_origins=ray_origins,
            ray_directions=ray_directions,
            multiple_hits=False,
        )

        blocked = np.zeros(end - start, dtype=bool)
        if index_ray.size > 0:
            hit_dist = np.linalg.norm(locations - ray_origins[index_ray], axis=1)
            hit_blocked = (hit_dist > epsilon) & (hit_dist < current_lengths[index_ray] - epsilon)
            np.logical_or.at(blocked, index_ray, hit_blocked)

        free = ~blocked
        np.add.at(free_lines_of_sight, current_permutations[:, 0], free)
        np.add.at(free_lines_of_sight, current_permutations[:, 1], free)
        np.add.at(n_lines_of_sight, current_permutations[:, 0], 1)
        np.add.at(n_lines_of_sight, current_permutations[:, 1], 1)

        convexity += float(np.sum(free))
        n_rays += free.shape[0]

    # zero-aware division
    n_lines_of_sight[n_lines_of_sight == 0] = 1
    free_lines_of_sight /= n_lines_of_sight
    convexity /= max(n_rays, 1)

    return pushed_samples, free_lines_of_sight, convexity
