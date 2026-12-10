"""Point-emission cone and timing fit for the WCSim topology pilot."""

import numpy as np

VERTEX_SEEDS_CM = ((0., 0., -125.), (0., 0., -65.), (0., 0., 0.))
LIGHT_SPEED_CM_NS = 22.5  # Approximate speed in water; not a timing calibration.


def fit_ring_vertex(xyz, times, bounds, cone_fit):
    """Score fixed seed vertices, then release the best one.

    One time per PMT is expected. The common emission time is profiled
    analytically at each step. This is a point-source approximation, not
    the full moving-track light model.
    """
    from scipy.optimize import least_squares

    if len(xyz) < 5:
        return {"free_ring_status": "too_few_pmts"}
    low, high = np.asarray(bounds, dtype=float)
    if not np.all(high > low):
        return {"free_ring_status": "invalid_geometry_bounds"}
    relative_time = times - np.min(times)

    def unpack(params):
        theta, phi = params[3:5]
        axis = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        offsets = xyz - params[:3]
        distances = np.linalg.norm(offsets, axis=1)
        rays = offsets / np.maximum(distances[:, None], 1e-9)
        angles = np.arccos(np.clip(rays @ axis, -1 + 1e-12, 1 - 1e-12))
        emission = relative_time - distances / LIGHT_SPEED_CM_NS
        return axis, angles - params[5], emission

    def residuals(params):
        _, angular, emission = unpack(params)
        # Fixed diagnostic scales set the relative weight of the two terms.
        return np.r_[angular / np.radians(10.), (emission - emission.mean()) / 3.]

    candidates = []
    for seed in VERTEX_SEEDS_CM:
        point = np.asarray(seed)
        if np.any(point < low) or np.any(point > high):
            continue
        offsets = xyz - point
        distances = np.linalg.norm(offsets, axis=1)
        if np.any(distances == 0):
            continue
        cone = cone_fit(offsets / distances[:, None])
        if not cone:
            continue
        axis = [cone[f"ring_axis_{k}"] for k in "xyz"]
        params = np.r_[point, np.arccos(np.clip(axis[2], -1, 1)),
                       np.arctan2(axis[1], axis[0]), np.radians(cone["ring_opening_deg"])]
        r = residuals(params)
        candidates.append((float(r @ r), params))
    if not candidates:
        return {"free_ring_status": "no_valid_seed"}

    seed_score, seed_params = min(candidates, key=lambda candidate: candidate[0])
    result = least_squares(
        residuals, seed_params,
        bounds=(np.r_[low, -np.inf, -np.inf, 0.],
                np.r_[high, np.inf, np.inf, np.pi / 2]),
        x_scale=[50., 50., 50., 1., 1., 1.], max_nfev=100,
    )
    axis, angular, emission = unpack(result.x)
    return {
        "free_ring_status": "converged" if result.success else "not_converged",
        "free_ring_seed_z_cm": float(seed_params[2]),
        "free_ring_seed_score": seed_score,
        "free_ring_score": float(2 * result.cost),
        **{f"free_ring_vertex_{k}_cm": float(v) for k, v in zip("xyz", result.x[:3])},
        **{f"free_ring_axis_{k}": float(v) for k, v in zip("xyz", axis)},
        "free_ring_opening_deg": float(np.degrees(result.x[5])),
        "free_ring_rms_deg": float(np.degrees(np.sqrt(np.mean(angular**2)))),
        "free_ring_timing_rms_ns": float(np.std(emission)),
        "free_ring_t0_ns": float(np.min(times) + np.mean(emission)),
        "free_ring_at_vertex_bound": bool(np.any(result.active_mask[:3])),
    }
