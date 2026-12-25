"""CPU checks. Run python -B explore25/test_credit25.py -v from the project root."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "official23")]
import credit25 as credit
import state_credit as original
import state_soko as soko

# DP-style interleaving. Trajectory "a" appears in two distinct prompts.
# Rows 6 and 9 are terminal, row 8 is a real empty response, row 10 is padding.
UID = ["q", "q", "u", "q", "q", "u", "q", "q", "u", "q", "__pad__"]
TRAJ = ["a", "b", "a", "a", "a", "a", "a", "b", "a", "b", "__pad__"]
SCORE = [1, 1, 0, 0, 1, .5, 1, 0, 1, .25, 1]
TERMINAL = [i in (6, 9) for i in range(len(UID))]
COUNT = [1, 2, 1, 3, 2, 1, 2, 2, 0, 3, 0]
REWARD = [float(t == "b") for t in TRAJ]
ZERO = [i not in (1, 4, 5) for i in range(len(UID))]
ARGS = UID, TRAJ, SCORE, TERMINAL, COUNT, REWARD
V1 = [.25, .25, -.125, -.25, .25, .125, 0, -.25, 0, 0, 0]
GATED = [.375, 0, 0, -.125, 0, 0, 0, 0, 0, 0, 0]


class Offsets(unittest.TestCase):
    def test_original_and_weighted_conservation(self):
        self.assertEqual(original.residuals(*ARGS, "state"), (V1, {"q"}))
        # guard/progress only change the scores supplied to the centering stage.
        self.assertEqual(set(credit.ARMS), {"v1", "weak", "decay", "zero", "guard", "progress"})
        for arm, factor in [("v1", 1), ("weak", .25), ("decay", .5),
                            ("guard", 1), ("progress", 1), ("zero", 1)]:
            with self.subTest(arm=arm):
                values, mixed = credit.offsets(*ARGS, ZERO, arm, 3, 5)
                self.assertEqual(mixed, {"q"})
                self.assertEqual(values, GATED if arm == "zero" else [factor*x for x in V1])
                for path in set(zip(UID, TRAJ)):
                    self.assertEqual(sum(v*n for u, t, v, n in zip(UID, TRAJ, values, COUNT)
                                         if (u, t) == path), 0)
                for i in (6, 8, 9, 10):
                    self.assertEqual(values[i], 0)

    def test_zero_recenters_before_applying_weight(self):
        # q/a has a gated center of 1/4 instead of 1/2. q/b and u/a
        # have only one eligible action each, so their residuals vanish.
        def gated(flags):
            return credit.offsets(*ARGS, flags, "zero", 1, 5)[0]
        self.assertEqual(gated(ZERO), GATED)
        self.assertEqual(gated([True]*len(UID)), V1)
        self.assertEqual(gated([False]*len(UID)), [0]*len(UID))
        self.assertEqual(gated([i in (0, 4) for i in range(len(UID))]), [0]*len(UID))

    def test_decay_one_based(self):
        self.assertEqual([credit.coefficient("decay", i, 5) for i in range(1, 6)],
                         [.5, .375, .25, .125, 0])
        self.assertEqual(credit.coefficient("decay", 1, 1), .5)
        self.assertEqual(credit.offsets(*ARGS, ZERO, "decay", 5, 5)[0], [0]*len(UID))
        for step in (0, 6):
            with self.assertRaises(ValueError):
                credit.coefficient("decay", step, 5)
        with self.assertRaises(ValueError):
            credit.coefficient("typo", 1, 5)


def board(player, box, goal, extra_walls=()):
    cells = list("######" + "#____#"*4 + "######")
    for i in extra_walls:
        cells[i] = "#"
    cells[goal] = "O"
    cells[player] = "S" if player == goal else "P"
    cells[box] = "√" if box == goal else "X"
    return "\n".join("\t".join(cells[i:i+6]) for i in range(0, 36, 6))


class Geometry(unittest.TestCase):
    def check_move(self, before, action, after, expected):
        key = soko.board_id(after)
        methods = soko.transition, credit.guard_transition, credit.progress_transition
        for method, score in zip(methods, expected):
            with self.subTest(method=method.__name__, action=action, after=after):
                self.assertEqual(method(before, action, after, {}), (key, score))

    def test_push_direction_and_corners(self):
        self.check_move(board(13, 14, 16), 4, board(14, 15, 16), (1, 1, 1))
        self.check_move(board(13, 14, 7), "right", board(14, 15, 7), (1, 0, 0))
        # The box approaches the goal in both cases. Walls above and to
        # the right trap it at 15. A goal at 15 is exempt from the veto.
        for goal, guarded in ((22, 0), (15, 1)):
            self.check_move(board(13, 14, goal, (9, 16)), "4",
                            board(14, 15, goal, (9, 16)), (1, guarded, guarded))

    def test_walk_direction_and_native_validation(self):
        self.check_move(board(13, 15, 13), "right", board(14, 15, 13), (.25, .25, .25))
        self.check_move(board(14, 15, 13), "left", board(13, 15, 13), (.25, .25, 0))
        before, after = board(13, 15, 7), board(14, 15, 7)
        for action, dest in [("left", before), ("up", after), ("invalid", after)]:
            self.check_move(before, action, dest, (0, 0, 0))
        # Native validates movement but the single-box scorer rejects missing goals.
        self.check_move(before.replace("O", "_"), 4, after.replace("O", "_"), (.25, 0, 0))

    def test_patched_runtime_calls_original_once(self):
        before, after = board(13, 14, 7), board(14, 15, 7)
        for rule in (credit.guard_transition, credit.progress_transition):
            with patch.object(soko, "v1_transition", wraps=soko.transition, create=True) as native, \
                    patch.object(soko, "transition", rule):
                self.assertEqual(soko.transition(before, 4, after, {}), (soko.board_id(after), 0))
                native.assert_called_once_with(before, 4, after, {})


class TensorUpdates(unittest.TestCase):
    @patch.dict(os.environ, CREDIT25_STEPS="5")
    def test_cpu_adjust_and_aliased_returns(self):
        try:
            import torch
            import numpy as np
        except ModuleNotFoundError as e:
            if e.name in ("torch", "numpy"):
                self.skipTest(f"CPU tensor check requires {e.name}")
            raise
        # Include holes and left padding. Exactly +/-1e-6 is outside the gate.
        masks = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 1]]
        mask = torch.tensor([masks[n] for n in COUNT], device="cpu")
        base = torch.zeros_like(mask, dtype=torch.float64)
        base[1, 3], base[4, 1], base[5, 1], base[3, 2] = -1e-6, -.3, 1e-6, -5e-7
        self.assertEqual((base.abs().amax(-1) < 1e-6).tolist(), ZERO)

        def batch():
            shared = base.clone()
            meta = dict(uid=UID, traj_uid=TRAJ, sc_change=SCORE,
                        sc_terminal=TERMINAL, episode_rewards=REWARD)
            return SimpleNamespace(batch=dict(advantages=shared, returns=shared, response_mask=mask.clone()),
                                   non_tensor_batch={k: np.array(v, dtype=object) for k, v in meta.items()})

        ref = batch()
        native = original.adjust(ref, "state")
        for arm, step, factor in [("v1", 3, 1), ("weak", 3, .25), ("decay", 3, .5),
                                  ("decay", 5, 0), ("guard", 3, 1), ("progress", 3, 1),
                                  ("zero", 3, 1)]:
            with self.subTest(arm=arm, step=step):
                obj = batch()
                stats = credit.adjust(obj, arm, step)
                expected = base.new_tensor(GATED if arm == "zero" else V1)[:, None]*factor*mask
                self.assertTrue(torch.equal(obj.batch["advantages"], base + expected))
                self.assertTrue(torch.equal(obj.batch["returns"], base))
                self.assertTrue(torch.equal(obj.batch["response_mask"], mask))
                self.assertEqual(set(obj.non_tensor_batch), {"uid", "traj_uid", "episode_rewards"})
                self.assertEqual(stats["state/token_sum"], 0)
                self.assertEqual(stats["state/decisions"], 10)
                self.assertEqual(stats["state/changed"], 0 if factor == 0 else 2 if arm == "zero" else 7)
                self.assertEqual(stats["state/gained_signal"], 0 if factor == 0 else 2 if arm == "zero" else 4)
                if arm == "v1":
                    self.assertEqual(stats, native)
                    self.assertTrue(torch.equal(obj.batch["advantages"], ref.batch["advantages"]))


if __name__ == "__main__":
    unittest.main()
