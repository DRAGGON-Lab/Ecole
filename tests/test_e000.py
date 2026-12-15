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
