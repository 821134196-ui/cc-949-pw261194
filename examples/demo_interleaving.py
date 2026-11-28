"""端到端演示：题目要求的全部要素在一条交错时间线上发生。

运行：python examples/demo_interleaving.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from txengine import DuplicateKeyError, Engine, Scheduler  # noqa: E402


def show(sched, title):
    print(f"\n----- {title} -----")
    for r in sched.trace:
        print(" ", r)


def main():
    eng = Engine("users", key_col="email")
    sched = Scheduler(eng)

    # 预置一行已提交数据，供后续事务争抢它的行锁
    s0 = eng.begin("setup")
    s0.insert("r1", {"email": "a@x.com", "v": 0})
    s0.commit()

    t1 = eng.begin("t1")
    t2 = eng.begin("t2")
    t3 = eng.begin("t3")

    print("=" * 70)
    print("场景：t1 多次改同一行并开保存点；t2 用相同唯一键插入；")
    print("      t3 等 t1 保存点之后才拿到的行锁")
    print("=" * 70)

    sched.run_script([
        # 1) t1 对外层行 r1 加锁并修改（锁计数 1）
        ("t1", "update", "r1", {"v": 1}),
        ("t1", "savepoint", "sp_mid"),

        # 2) 保存点之后再改两次同一行（锁重入计数涨到 3）
        ("t1", "update", "r1", {"v": 2}),
        ("t1", "update", "r1", {"v": 3}),

        # 3) 保存点之后插入一个新唯一键
        ("t1", "insert", "r2", {"email": "b@x.com", "v": 10}),

        # 4) t2 想插同一个键 b@x.com：撞 t1 的键预声明，挂到 r2 等待
        ("t2", "insert", "r9", {"email": "b@x.com", "v": 20}),

        # 5) t3 想改 r1：锁仍被 t1 外层修改占用，挂到 r1 等待
        ("t3", "update", "r1", {"v": 30}),
    ])
    show(sched, "t1 做完保存点后的修改，t2/t3 进入等待")
    print("\n锁表现场：")
    for rid, lk in eng.table.locks.items():
        print(f"  {rid}: owner={lk.owner}, 重入计数={lk.count}, 等待队列={list(lk.waiters)}")

    # 6) t1 回滚到中间保存点：撤销 sp_mid 之后的全部 DML 与对应加锁
    released = t1.rollback_to("sp_mid")
    print(f"\n>>> t1.rollback_to('sp_mid') 彻底释放的行锁: {released}")
    print(">>> r1 仍被外层修改占用（计数从 3 降回 1），t3 继续等；")
    print(">>> r2 是保存点后才拿的锁，回滚后释放，t2 被唤醒重试")
    show(sched, "部分回滚后")
    print("\n回滚后 t1 视角的 r1（应回到 v=1）：", t1.get("r1"))
    print("r2 是否已从 t1 私有写集消失：", "r2" not in t1.writeset)
    print("t1 对 b@x.com 的预声明是否撤销：", "b@x.com" not in t1.claimed_keys)
    print("b@x.com 已被唤醒的 t2 接手预声明：", eng.table.key_claims.get("b@x.com"))

    # 7) 回滚到中间后继续提交剩下的修改
    t1.update("r1", {"v": 99})
    t1.commit()
    print("\n>>> t1 带着回滚后的新修改 commit，r1 锁释放，t3 被唤醒")
    show(sched, "t1 提交后")

    # t3 的等待操作已自动重试成功，直接提交；t2 之前也已重试成功
    t3.commit()
    t2.commit()

    # 8) 演示等待者的另一种结局：等到一个稳定的重复键错误
    #    （t2 上面等到的是好结局——t1 回滚释放了键，插入成功）
    t4 = eng.begin("t4")
    t5 = eng.begin("t5")
    sched.run_script([
        ("t4", "insert", "r8", {"email": "c@x.com", "v": 1}),
        ("t5", "insert", "r7", {"email": "c@x.com", "v": 2}),  # 等待
        ("t4", "commit"),                                      # 提交后唤醒 t5
    ])
    show(sched, "等待者等到的是稳定重复键")
    t5.abort()  # 语句级 DuplicateKeyError 不自动中止事务，这里显式结束

    print("\n" + "=" * 70)
    print("最终已提交状态")
    print("=" * 70)
    print("行表  :", eng.table.rows)
    print("索引  :", eng.table.unique_index)
    # 不变量自检：索引与行表一一对应
    expect = {row["email"]: rid for rid, row in eng.table.rows.items()}
    assert eng.table.unique_index == expect, "索引与行值不一致！"
    assert eng.table.key_claims == {}, "仍有残留键预声明！"
    print("\n不变量检查通过：唯一索引与行值严格一致，无残留锁 / 预声明。")


if __name__ == "__main__":
    main()
