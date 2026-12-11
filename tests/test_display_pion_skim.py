import numpy as np

from scripts.display_pion_skim import (
    beam_angles, cone_rays, cylinder_intersections, draw_event, draw_standard_event,
    pick_examples, project_cone,
)
from scripts.plot_event import DEFAULT_MAPPING_PATH, _event_display


def test_beam_angles_use_fixed_z_axis():
    phi, cos_theta = beam_angles(np.array([[1., 0., 0.], [0., 1., -1.], [0., 0., 2.]]))
    np.testing.assert_allclose(phi, [0., 90., 0.])
    np.testing.assert_allclose(cos_theta, [0., -1 / np.sqrt(2), 1.])


def test_cone_rays_and_wall_intersections():
    axis = [0., 0., -1.]
    beta = np.sqrt(1 - (1 + 200 / 139.57039)**-2)
    c = 1 / (1.333 * beta)
    angle, rays = cone_rays(axis, 200., 1.333)
    np.testing.assert_allclose(angle, np.degrees(np.arccos(c)))
    np.testing.assert_allclose(rays @ axis, c)
    assert cone_rays(axis, 10., 1.333) is None
    points, surfaces = cylinder_intersections(np.zeros(3), np.array([[0, 0, -1], [0, -1, 0], [0, 1, 0]]),
                                              150., -130., 130.)
    np.testing.assert_allclose(points, [[0, 0, -150], [0, -130, 0], [0, 130, 0]])
    assert surfaces.tolist() == [0, 1, 2]
    segments = project_cone(np.zeros(3), rays, DEFAULT_MAPPING_PATH, _event_display().mPMT_2D_projection)
    assert len(segments) >= 2  # The backward cone straddles the barrel seam.
    assert all(np.max(np.abs(np.diff(segment[:, 0]))) < 1 for segment in segments)


def test_pick_examples_and_render(tmp_path):
    import matplotlib
    matplotlib.use("Agg")

    example = dict(selected="True", truth_direction_z="-.5", fit_cz=".5",
                   prompt_pmts="3", event_index="9", fit_input_event_index="1",
                   pion_kinetic_energy_mev="200", truth_phi_deg="90",
                   truth_vertex_x_cm="0", truth_vertex_y_cm="0", truth_vertex_z_cm="0")
    assert pick_examples([dict(example, prompt_pmts="2"), example]) == [example]
    pmts = np.eye(3) * 10
    draw_event(example, pmts, dict(enumerate(pmts)), np.array([0, 1, 2, 1]),
               np.array([1., 2., 3., 4.]), np.array([2., 4., 6., 1.]), tmp_path)
    assert (tmp_path / "pion_skim_0001.png").stat().st_size > 0
    assert (tmp_path / "pion_skim_0001_angles.png").stat().st_size > 0
    draw_standard_event(example, np.array([1842, 1841, 1842]), np.array([1., 2., 3.]),
                        tmp_path, DEFAULT_MAPPING_PATH, 1)
    assert (tmp_path / "pion_skim_0001_wcte.png").stat().st_size > 0
    example.update(fit_x=0., fit_y=424.763, fit_z=0., fit_cx=0., fit_cy=0.,
                   fit_cz=-1., fit_initial_kinetic_energy_mev=200.)
    draw_standard_event(example, np.array([1842, 1841]), np.array([1., 2.]),
                        tmp_path, DEFAULT_MAPPING_PATH, 1, ("wcte", 1.333))
    assert (tmp_path / "pion_skim_0001_wcte_cones.png").stat().st_size > 0
