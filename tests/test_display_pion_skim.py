import numpy as np

from scripts.display_pion_skim import draw_event, pick_examples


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
