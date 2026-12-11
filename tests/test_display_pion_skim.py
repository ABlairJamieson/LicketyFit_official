import numpy as np

from scripts.display_pion_skim import beam_angles, draw_event, draw_standard_event, pick_examples
from scripts.plot_event import DEFAULT_MAPPING_PATH


def test_beam_angles_use_fixed_z_axis():
    phi, cos_theta = beam_angles(np.array([[1., 0., 0.], [0., 1., -1.], [0., 0., 2.]]))
    np.testing.assert_allclose(phi, [0., 90., 0.])
    np.testing.assert_allclose(cos_theta, [0., -1 / np.sqrt(2), 1.])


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
