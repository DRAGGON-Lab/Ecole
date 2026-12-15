from experiments.E000.tasks import BUDGETS, TASKS, partitions


def test_e000_budgets_and_controls():
    for task in TASKS:
        rows, hashes = partitions(task, BUDGETS["study"], 64)
        assert hashes == partitions(task, BUDGETS["study"], 64)[1]
        assert len(set(hashes.values())) == 3
        assert [len(split) * 64 for split in rows.values()] == [262144, 65536, 131072]
        for split in rows.values():
            assert all(len(x) == 64 for x in split)
            if task == "random":
                assert all("Q" not in x for x in split)
            else:
                assert all(x[4] == x[-2] == "Q" and x[5] == x[0] for x in split)
                assert all(x[-1] == (x[0] if task == "recall" else x[-3]) for x in split)
        if task == "recall":
            for split in (rows["validation"], rows["test"]):
                for i in range(0, len(split), 4):
                    group = split[i : i + 4]
                    assert len({x[31:-1] for x in group}) == 1
                    assert {x[-1] for x in group} == set("0123")


def test_matrix_is_balanced():
    from experiments.E000.matrix import grid

    for phase, expected in [("controls", 9), ("confirm", 15), ("length", 12)]:
        runs = list(grid(phase))
        assert len(runs) == len(set(runs)) == expected
        for stage, task, model, horizon, seed, length in runs:
            assert stage in BUDGETS
            if phase == "confirm":
                assert task == "recall" and length == 64
                assert seed in (17, 42, 73)
                assert model != "full" or horizon == 2
    assert {x[4] for x in grid("confirm")} == {17, 42, 73}


def test_matched_quartets_all_lengths():
    from experiments.E000.tasks import examples

    for length in (64, 128, 256, 512, 1024):
        rows = examples("recall", "validation", 4, length)
        assert all(len(r) == length for r in rows)
        assert len({r[31:-1] for r in rows}) == 1
        assert len({r[-1] for r in rows}) == 4
