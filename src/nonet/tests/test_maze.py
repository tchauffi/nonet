import unittest

import numpy as np
import torch

from nonet.maze import MASK, OPEN, PATH, WALL, MazeJudge, generate_maze, make_samples


class TestMazeGeneration(unittest.TestCase):
    def test_perfect_maze_structure(self):
        """A backtracker maze is a spanning tree: rooms*2 - 1 open cells."""
        rng = np.random.default_rng(0)
        for _ in range(20):
            g = generate_maze(7, rng)
            self.assertEqual(g.shape, (15, 15))
            self.assertEqual((g == 0).sum(), 2 * 49 - 1)
            # border stays walled
            self.assertTrue(g[0].all() and g[-1].all()
                            and g[:, 0].all() and g[:, -1].all())

    def test_samples_consistent(self):
        q, a, lens = make_samples(50, rooms=7, seed=1)
        self.assertTrue(((q == WALL) == (a == WALL)).all())
        # givens: exactly the two endpoints
        self.assertTrue(((q == PATH).sum(axis=1) == 2).all())
        # every blank labeled OPEN or PATH in the answer
        blank = q == MASK
        self.assertTrue(np.isin(a[blank], [OPEN, PATH]).all())
        self.assertTrue((lens == (a == PATH).sum(axis=1)).all())


class TestMazeJudge(unittest.TestCase):
    def setUp(self):
        q, a, _ = make_samples(200, rooms=7, seed=2)
        self.q = torch.from_numpy(q.astype(np.int64))
        self.a = torch.from_numpy(a.astype(np.int64))
        self.judge = MazeJudge(side=15)

    def test_true_answers_valid(self):
        self.assertTrue(self.judge.is_valid(self.a, self.q).all())

    def test_extra_path_cell_invalid(self):
        broken = self.a.clone()
        idx = ((self.a == OPEN) & (self.q == MASK)).float().argmax(dim=1)
        broken[torch.arange(len(broken)), idx] = PATH
        self.assertFalse(self.judge.is_valid(broken, self.q).any())

    def test_missing_path_cell_invalid(self):
        broken = self.a.clone()
        idx = ((self.a == PATH) & (self.q == MASK)).float().argmax(dim=1)
        broken[torch.arange(len(broken)), idx] = OPEN
        self.assertFalse(self.judge.is_valid(broken, self.q).any())

    def test_unfilled_board_invalid(self):
        broken = self.a.clone()
        idx = (self.q == MASK).float().argmax(dim=1)
        broken[torch.arange(len(broken)), idx] = MASK
        self.assertFalse(self.judge.is_valid(broken, self.q).any())

    def test_wall_on_blank_invalid(self):
        broken = self.a.clone()
        idx = ((self.a == OPEN) & (self.q == MASK)).float().argmax(dim=1)
        broken[torch.arange(len(broken)), idx] = WALL
        self.assertFalse(self.judge.is_valid(broken, self.q).any())

    def test_disconnected_two_segment_path_invalid(self):
        """Hand-built 5x5 maze: one corridor row, two path segments with a gap.

        Degrees alone can't catch a wrong OPEN gap between segments unless the
        segment ends look like endpoints -- this board instead has four
        degree-1 cells, two of which aren't givens, plus a disconnect."""
        wall_row = [WALL] * 5
        q = torch.tensor([wall_row,
                          [WALL, PATH, MASK, MASK, PATH],
                          wall_row, wall_row, wall_row]).view(1, -1)
        pred = torch.tensor([wall_row,
                             [WALL, PATH, OPEN, PATH, PATH],
                             wall_row, wall_row, wall_row]).view(1, -1)
        good = torch.tensor([wall_row,
                             [WALL, PATH, PATH, PATH, PATH],
                             wall_row, wall_row, wall_row]).view(1, -1)
        judge = MazeJudge(side=5)
        self.assertFalse(judge.is_valid(pred, q).item())
        self.assertTrue(judge.is_valid(good, q).item())


if __name__ == "__main__":
    unittest.main()
