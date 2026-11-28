"""引擎功能与并发语义测试。运行：python -m unittest -v"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from txengine import (  # noqa: E402
    DuplicateKeyError,
    Engine,
    NotFoundError,
    ResourceBlocked,
    SavepointError,
    Scheduler,
    TOMBSTONE,
)


def make():
    eng = Engine("users", "email")
    sched = Scheduler(eng)
    return eng, sched


def trace_by(trace, tid, status=None):
    out = [r for r in trace if r.tid == tid and (status is None or r.status == status)]
    return out


class BasicTests(unittest.TestCase):
    def test_insert_commit_visible(self):
        eng, sched = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.commit()
        self.assertEqual(eng.table.rows, {"r1": {"email": "a@x", "n": 1}})
        self.assertEqual(eng.table.unique_index, {"a@x": "r1"})
        self.assertEqual(eng.table.locks, {})

    def test_abort_removes_everything(self):
        eng, sched = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.abort()
        self.assertEqual(eng.table.rows, {})
        self.assertEqual(eng.table.unique_index, {})
        self.assertEqual(eng.table.key_claims, {})
        self.assertEqual(eng.table.locks, {})

    def test_private_reads_own_uncommitted(self):
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        rid, row = t1.get_by_key("a@x")
        self.assertEqual((rid, row), ("r1", {"email": "a@x", "n": 1}))
        # 其他事务看不到未提交数据
        t2 = eng.begin("t2")
        with self.assertRaises(NotFoundError):
            t2.get_by_key("a@x")


class SavepointTests(unittest.TestCase):
    def test_update_same_row_then_partial_rollback(self):
        """同一行改多次，回滚到中间位置后继续提交剩下的修改。"""
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.savepoint("sp1")
        t1.update("r1", {"n": 2})
        t1.update("r1", {"n": 3})
        self.assertEqual(t1.get("r1")["n"], 3)

        t1.rollback_to("sp1")
        self.assertEqual(t1.get("r1")["n"], 1)
        # 回滚后还能继续干活并提交
        t1.update("r1", {"n": 9})
        t1.commit()
        self.assertEqual(eng.table.rows["r1"], {"email": "a@x", "n": 9})

    def test_insert_rollback_then_reinsert_same_key(self):
        """保存点后插入唯一键，回滚撤销后键重新空闲，可再插。"""
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.savepoint("sp")
        t1.insert("r2", {"email": "b@x", "n": 2})
        rid, _ = t1.get_by_key("b@x")
        self.assertEqual(rid, "r2")

        t1.rollback_to("sp")
        with self.assertRaises(NotFoundError):
            t1.get_by_key("b@x")
        # 预声明也撤销，别人（在本事务里）可重用该键
        t1.insert("r3", {"email": "b@x", "n": 3})
        t1.commit()
        self.assertEqual(eng.table.unique_index, {"a@x": "r1", "b@x": "r3"})
        self.assertNotIn("r2", eng.table.rows)

    def test_delete_rollback_restores_index(self):
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.savepoint("sp")
        t1.delete("r1")
        with self.assertRaises(NotFoundError):
            t1.get_by_key("a@x")
        t1.rollback_to("sp")
        rid, row = t1.get_by_key("a@x")
        self.assertEqual((rid, row["n"]), ("r1", 1))
        t1.commit()

    def test_rollback_key_change_keeps_index_consistent(self):
        """改了唯一键又部分撤销：索引 delta 与行值一起还原。"""
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.savepoint("sp")
        t1.update("r1", {"email": "b@x"})
        self.assertEqual(t1.idx_local, {"a@x": TOMBSTONE, "b@x": "r1"})
        t1.rollback_to("sp")
        # 语义检查：回滚后按键读回旧值，且新键的预声明已撤销
        self.assertEqual(t1.get("r1")["email"], "a@x")
        with self.assertRaises(NotFoundError):
            t1.get_by_key("b@x")
        # 新键 b@x 的预声明随回滚撤销；初始的 a@x 声明仍然合法保留
        self.assertEqual(t1.claimed_keys, {"a@x"})
        self.assertNotIn("b@x", eng.table.key_claims)
        # 本地 delta 与已提交视图合并后必须与行值一致
        merged = dict(eng.table.unique_index)
        for k, v in t1.idx_local.items():
            if v is TOMBSTONE:
                merged.pop(k, None)
            else:
                merged[k] = v
        self.assertEqual(merged, {"a@x": "r1"})
        t1.commit()
        self.assertEqual(eng.table.unique_index, {"a@x": "r1"})

    def test_unknown_savepoint_and_later_savepoints_dropped(self):
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.savepoint("a")
        t1.savepoint("b")
        with self.assertRaises(SavepointError):
            t1.rollback_to("nope")
        t1.rollback_to("a")
        with self.assertRaises(SavepointError):
            t1.rollback_to("b")  # b 建立在 a 之后，随回滚一起丢弃


class LockTests(unittest.TestCase):
    def test_reentrant_count_survives_partial_rollback(self):
        """外层持有的锁与保存点内新增的重入持有要区分开。"""
        eng, _ = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})   # 第 1 次持锁
        t1.savepoint("sp")
        t1.update("r1", {"n": 2})                    # 第 2 次（重入）
        lock = eng.table.locks["r1"]
        self.assertEqual((lock.owner, lock.count), ("t1", 2))

        released = t1.rollback_to("sp")
        # 回滚只减掉保存点内的那次：锁仍被外层占用，不在释放列表里
        self.assertEqual(released, [])
        lock = eng.table.locks["r1"]
        self.assertEqual((lock.owner, lock.count), ("t1", 1))

        t1.commit()
        self.assertNotIn("r1", eng.table.locks)

    def test_lock_acquired_after_savepoint_is_released_on_rollback(self):
        eng, sched = make()
        t1 = eng.begin("t1")
        t1.insert("r1", {"email": "a@x", "n": 1})
        t1.savepoint("sp")
        t1.insert("r2", {"email": "b@x", "n": 2})   # 保存点后才拿到 r2 的锁

        t2 = eng.begin("t2")
        with self.assertRaises(ResourceBlocked):
            t2._acquire_row_lock("r2")

        released = t1.rollback_to("sp")
        # r2 的锁在保存点之后获取，回滚后彻底释放（无主）
        self.assertEqual(released, ["r2"])
        lock = eng.table.locks.get("r2")
        self.assertTrue(lock is None or lock.owner is None)
        # r1 的锁仍在外层事务手里
        self.assertEqual(eng.table.locks["r1"].owner, "t1")
        t1.commit()


class InterleavingTests(unittest.TestCase):
    def test_waiter_resumed_after_holder_commit(self):
        """其他事务用相同键插入：先等待，持有者提交后被唤醒并落定为重复键。"""
        eng, sched = make()
        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        sched.run_script([
            ("t1", "insert", "r1", {"email": "a@x", "n": 1}),
            ("t2", "insert", "r9", {"email": "a@x", "n": 2}),  # 不同 row_id，撞键
            ("t1", "commit"),                                   # 唤醒 t2 重试
        ])
        # t2 先 waiting，随后 resumed-error（稳定重复键）
        self.assertEqual(
            [r.status for r in trace_by(sched.trace, "t2")],
            ["waiting", "resumed-error"],
        )
        err = [r for r in sched.trace if r.status == "resumed-error"][0]
        self.assertIn("DuplicateKeyError", err.detail)
        # 等待队列已清空，t2 仍活跃（语句级错误，不强制中止事务）
        self.assertIsNone(t2.waiting_on)
        self.assertEqual(t2.status, "active")
        t2.abort()

    def test_waiter_succeeds_when_holder_rolls_back(self):
        """持有者全量回滚后，等待者重试成功拿到同一个键。"""
        eng, sched = make()
        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        sched.run_script([
            ("t1", "insert", "r1", {"email": "a@x", "n": 1}),
            ("t2", "insert", "r9", {"email": "a@x", "n": 2}),  # 撞键，等待
            ("t1", "abort"),                                    # 键彻底释放
        ])
        self.assertEqual(
            [r.status for r in trace_by(sched.trace, "t2")],
            ["waiting", "resumed-ok"],
        )
        t2.commit()
        self.assertEqual(eng.table.unique_index, {"a@x": "r9"})

    def test_partial_rollback_wakes_waiter_on_released_row_only(self):
        """部分回滚只唤醒被释放行的等待者，仍占用的行继续等。"""
        eng, sched = make()
        # 两行先提交，之后的事务争的是"已提交行"的写锁
        setup = eng.begin("setup")
        setup.insert("r1", {"email": "a@x", "n": 1})
        setup.insert("r2", {"email": "b@x", "n": 2})
        setup.commit()

        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        t3 = eng.begin("t3")
        sched.run_script([
            ("t1", "update", "r1", {"n": 10}),                  # t1 持 r1
            ("t1", "savepoint", "sp"),
            ("t1", "update", "r2", {"n": 20}),                  # 保存点后拿 r2
            ("t2", "delete", "r2"),                             # 等 r2
            ("t3", "update", "r1", {"n": 7}),                   # 等 r1
            ("t1", "rollback_to", "sp"),                        # 只放 r2
        ])
        self.assertEqual(
            [r.status for r in trace_by(sched.trace, "t2")],
            ["waiting", "resumed-ok"],                          # r2 锁释放，t2 成功删
        )
        self.assertEqual(
            [r.status for r in trace_by(sched.trace, "t3")],
            ["waiting"],                                        # r1 仍被 t1 外层占用
        )
        self.assertIsNotNone(t3.waiting_on)
        # r2 已不属于 t1：唤醒后的 t2 拿到了它（删除操作要持锁到自身结束）
        self.assertEqual(eng.table.locks["r2"].owner, "t2")
        self.assertEqual(eng.table.locks["r1"].owner, "t1")

        t1.commit()                                             # 放 r1
        self.assertEqual(
            [r.status for r in trace_by(sched.trace, "t3")],
            ["waiting", "resumed-ok"],
        )
        t2.commit()
        t3.commit()
        # 最终：r2 被 t2 删除；r1 经过 t1、t3 两次修改
        self.assertNotIn("r2", eng.table.rows)
        self.assertEqual(eng.table.rows["r1"]["n"], 7)

    def test_fifo_fairness(self):
        eng, sched = make()
        setup = eng.begin("setup")
        setup.insert("r1", {"email": "a@x", "n": 1})
        setup.commit()
        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        t3 = eng.begin("t3")
        sched.run_script([
            ("t1", "update", "r1", {"n": 2}),
            ("t2", "update", "r1", {"n": 3}),
            ("t3", "update", "r1", {"n": 4}),
        ])
        lock = eng.table.locks["r1"]
        self.assertEqual(list(lock.waiters), ["t2", "t3"])
        t1.commit()
        # t2 先被唤醒；它还没提交，t3 必须继续排队
        self.assertEqual(list(lock.waiters), ["t3"])
        self.assertIsNone(t2.waiting_on)
        self.assertIsNotNone(t3.waiting_on)
        t2.commit()
        self.assertIsNone(t3.waiting_on)
        t3.commit()
        self.assertEqual(eng.table.rows["r1"]["n"], 4)

    def test_abort_while_waiting_is_clean(self):
        """等待中的事务被外部中止：出队、清现场，不影响持锁方与其他等待者。"""
        eng, sched = make()
        setup = eng.begin("setup")
        setup.insert("r1", {"email": "a@x", "n": 1})
        setup.commit()
        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        t3 = eng.begin("t3")
        sched.run_script([
            ("t1", "update", "r1", {"n": 2}),
            ("t2", "update", "r1", {"n": 3}),
            ("t3", "update", "r1", {"n": 4}),
        ])
        self.assertEqual(list(eng.table.locks["r1"].waiters), ["t2", "t3"])
        t2.abort()  # 等待中中止
        self.assertEqual(t2.status, "aborted")
        self.assertEqual(list(eng.table.locks["r1"].waiters), ["t3"])
        t1.commit()  # 应直接唤醒 t3，不碰已死的 t2
        self.assertIsNone(t3.waiting_on)
        t3.commit()
        self.assertEqual(eng.table.rows["r1"]["n"], 4)

    def test_deadlock_detection_picks_victim(self):
        """t1 持 r1 等 r2，t2 持 r2 等 r1：检测环并中止牺牲者。"""
        eng, sched = make()
        setup = eng.begin("setup")
        setup.insert("r1", {"email": "a@x", "n": 1})
        setup.insert("r2", {"email": "b@x", "n": 2})
        setup.commit()
        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        sched.run_script([
            ("t1", "update", "r1", {"n": 9}),   # t1 持 r1
            ("t2", "update", "r2", {"n": 9}),   # t2 持 r2
            ("t1", "update", "r2", {"n": 9}),   # t1 等 r2
            ("t2", "update", "r1", {"n": 9}),   # t2 等 r1，成环
        ])
        victim = sched.check_deadlock()
        self.assertIn(victim, ("t1", "t2"))
        survivor = "t2" if victim == "t1" else "t1"
        # 牺牲者回滚放锁，幸存者的等待被自动满足
        self.assertIsNone(eng.txns[survivor].waiting_on)
        eng.txns[survivor].commit()


class IndexConsistencyTests(unittest.TestCase):
    def test_index_matches_rows_after_all_kinds_of_rollback(self):
        """随机化操作后做不变量检查：索引条目必须与行的实际键一一对应。"""
        import random

        rng = random.Random(20261128)
        eng, sched = make()
        txn = eng.begin("t1")
        seq = 0
        for _ in range(400):
            choice = rng.random()
            if choice < 0.35:
                seq += 1
                k = rng.randint(1, 8)
                try:
                    txn.insert(f"r{seq}", {"email": f"k{k}", "n": seq})
                except DuplicateKeyError:
                    pass
            elif choice < 0.55:
                live = [rid for rid, v in txn.writeset.items() if v is not TOMBSTONE]
                if live:
                    rid = rng.choice(live)
                    new_k = rng.randint(1, 8)
                    try:
                        txn.update(rid, {"email": f"k{new_k}"})
                    except DuplicateKeyError:
                        pass
            elif choice < 0.7:
                live = [rid for rid, v in txn.writeset.items() if v is not TOMBSTONE]
                if live:
                    txn.delete(rng.choice(live))
            elif choice < 0.85:
                txn.savepoint(f"sp{seq}")
            else:
                if txn.savepoints:
                    name = rng.choice(list(txn.savepoints))
                    txn.rollback_to(name)

            # 每个步骤后都校验：私有索引 delta 与私有行视图严格一致
            expected = {}
            for rid, row in txn.writeset.items():
                if row is not TOMBSTONE:
                    expected[row["email"]] = rid
            # idx_local 只存"与已提交视图不同"的条目，合并视图应为 expected
            merged = dict(eng.table.unique_index)
            for k, v in txn.idx_local.items():
                if v is TOMBSTONE:
                    merged.pop(k, None)
                else:
                    merged[k] = v
            self.assertEqual(merged, expected, "部分撤销后索引与行值不一致")

        txn.commit()
        # 提交后：全局索引与全局行表严格一一对应
        final_index = {row["email"]: rid for rid, row in eng.table.rows.items()}
        self.assertEqual(eng.table.unique_index, final_index)
        self.assertEqual(eng.table.key_claims, {})
        self.assertEqual(eng.table.locks, {})

    def test_index_invariant_many_seeds(self):
        """多种子随机压测：每一步之后私有视图与索引合并结果必须一致。"""
        import random

        for seed in range(50):
            rng = random.Random(seed)
            eng, _ = make()
            txn = eng.begin("t1")
            seq = 0
            for _ in range(300):
                choice = rng.random()
                if choice < 0.35:
                    seq += 1
                    try:
                        txn.insert(
                            f"r{seq}",
                            {"email": f"k{rng.randint(1, 6)}", "n": seq},
                        )
                    except DuplicateKeyError:
                        pass
                elif choice < 0.55:
                    live = [r for r, v in txn.writeset.items() if v is not TOMBSTONE]
                    if live:
                        try:
                            txn.update(
                                rng.choice(live),
                                {"email": f"k{rng.randint(1, 6)}"},
                            )
                        except DuplicateKeyError:
                            pass
                elif choice < 0.7:
                    live = [r for r, v in txn.writeset.items() if v is not TOMBSTONE]
                    if live:
                        txn.delete(rng.choice(live))
                elif choice < 0.85:
                    txn.savepoint(f"sp{seq}")
                elif txn.savepoints:
                    txn.rollback_to(rng.choice(list(txn.savepoints)))

                expected = {
                    row["email"]: rid
                    for rid, row in txn.writeset.items()
                    if row is not TOMBSTONE
                }
                merged = dict(eng.table.unique_index)
                for k, v in txn.idx_local.items():
                    if v is TOMBSTONE:
                        merged.pop(k, None)
                    else:
                        merged[k] = v
                self.assertEqual(merged, expected, f"seed={seed} 索引与行值不一致")
            txn.commit()
            final_index = {row["email"]: rid for rid, row in eng.table.rows.items()}
            self.assertEqual(eng.table.unique_index, final_index, f"seed={seed} 提交后不一致")

    def test_waiter_on_updated_row_resumed_after_partial_rollback(self):
        """等待者卡在"保存点后的更新"上；部分回滚释放该行后唤醒成功。"""
        eng, sched = make()
        setup = eng.begin("setup")
        setup.insert("r1", {"email": "a@x", "n": 1})
        setup.commit()
        t1 = eng.begin("t1")
        t2 = eng.begin("t2")
        sched.run_script([
            ("t1", "savepoint", "sp"),
            ("t1", "update", "r1", {"n": 2}),       # 保存点后拿锁（重入计数 1）
            ("t2", "update", "r1", {"n": 3}),       # 等待
            ("t1", "rollback_to", "sp"),            # 更新撤销，锁归零，t2 唤醒
        ])
        self.assertEqual(
            [r.status for r in trace_by(sched.trace, "t2")],
            ["waiting", "resumed-ok"],
        )
        self.assertEqual(t2.get("r1")["n"], 3)
        t2.commit()
        self.assertEqual(eng.table.rows["r1"]["n"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
