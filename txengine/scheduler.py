"""交错运行入口：协作式单线程调度器。

用法（脚本就是交错执行序列，元素为 ``(tid, 操作, 参数...)``）::

    sched = Scheduler(Engine("users", "email"))
    trace = sched.run_script([
        ("t1", "insert", "r1", {"email": "a@x", "n": 1}),
        ("t2", "insert", "r2", {"email": "a@x", "n": 2}),   # 阻塞
        ("t1", "savepoint", "sp"),
        ("t1", "update", "r1", {"n": 2}),
        ("t1", "rollback_to", "sp"),                        # 回滚到中间
        ("t1", "commit"),                                   # 等待者此刻被唤醒
        ("t2", ...),                                        # 自动重试后的结局
    ])

调度模型
--------
* 单线程协作式：每个脚本步骤"运行到完成或阻塞"为止，没有真正的线程切换，
  因此交错顺序完全由脚本决定，可复现。
* 事务方法抛 ``ResourceBlocked`` 时，调度器把事务登记进该行的 FIFO
  等待队列并保存现场（操作名 + 参数），随后立即返回，脚本可继续推进
  其他事务。
* 行锁被彻底释放（commit / abort / 保存点回滚使重入计数归零）时，
  引擎回调调度器：队首事务出队，**带着原参数自动重试** 被阻塞的操作。
"""

from .errors import (
    DeadlockError,
    DuplicateKeyError,
    EngineError,
    NotFoundError,
    ResourceBlocked,
)


class StepResult:
    def __init__(self, seq, tid, op, args, status, detail=None):
        self.seq = seq
        self.tid = tid
        self.op = op
        self.args = args
        # ok | waiting | resumed-ok | resumed-error | error
        self.status = status
        self.detail = detail

    def __repr__(self):
        a = ", ".join(repr(x) for x in self.args)
        return f"#{self.seq} {self.tid}.{self.op}({a}) -> {self.status}: {self.detail}"


class Scheduler:
    def __init__(self, engine):
        self.engine = engine
        engine.on_lock_released(self._on_lock_released)
        self.trace = []
        self._seq = 0

    def _record(self, tid, op, args, status, detail=None):
        self._seq += 1
        rec = StepResult(self._seq, tid, op, args, status, detail)
        self.trace.append(rec)
        return rec

    # ------------------------------------------------------------------
    # 对外：执行一步
    # ------------------------------------------------------------------
    def call(self, txn, op, args):
        method = getattr(txn, op, None)
        if method is None or op not in (
            "insert", "update", "delete", "get", "get_by_key",
            "savepoint", "rollback_to", "commit", "abort",
        ):
            raise ValueError(f"不支持的事务操作: {op!r}")
        try:
            result = method(*args)
            self._record(txn.tid, op, args, "ok", result)
            return result
        except ResourceBlocked as blk:
            # 进入等待：登记 FIFO 队列、保存现场。
            # 锁对象必须由持锁方先创建；空锁（无主、无等待者）不允许残留，
            # 否则"锁表中存在该 row_id"就不能再表示"锁仍被占用"。
            lock = self.engine.table.get_lock(blk.row_id)
            if lock is None:
                raise RuntimeError(
                    f"事务 {txn.tid!r} 等待的行 {blk.row_id!r} 上不存在锁状态"
                )
            if txn.tid not in lock.waiters:
                lock.waiters.append(txn.tid)
            txn.waiting_on = (blk.row_id, op, tuple(args))
            self._record(
                txn.tid, op, args, "waiting",
                f"等待行 {blk.row_id!r}（持有者 {blk.holder!r}，"
                f"队列 {list(lock.waiters)}）",
            )
            return None

    def run_script(self, script):
        """按顺序执行交错脚本，返回完整 trace。"""
        for step in script:
            tid, op, *args = step
            txn = self.engine.txns[tid]
            if txn.waiting_on is not None:
                raise EngineError(
                    f"事务 {tid!r} 正在等待行 {txn.waiting_on[0]!r}，"
                    "它的下一个动作只能由锁释放自动触发"
                )
            self.call(txn, op, args)
        return self.trace

    # ------------------------------------------------------------------
    # 锁释放回调：唤醒队首等待者并重试
    # ------------------------------------------------------------------
    def _on_lock_released(self, row_id):
        """行锁被彻底释放时唤醒等待者。

        注意：触发回调时锁对象可能已从锁表删除（计数归零即删），
        因此不能再查锁表，而要扫描各事务保存的 waiting_on 现场。
        """
        lock = self.engine.table.locks.get(row_id)
        # 还有等待者登记在锁队列里时，以 FIFO 队首为准
        waiter_tid = lock.waiters[0] if (lock is not None and lock.waiters) else None
        if waiter_tid is None:
            # 锁对象已删除：从等待现场里找回阻塞在该行的事务
            for tid, txn in self.engine.txns.items():
                if txn.waiting_on is not None and txn.waiting_on[0] == row_id:
                    waiter_tid = tid
                    break
        if waiter_tid is None:
            return
        txn = self.engine.txns.get(waiter_tid)
        if txn is None or txn.status != "active" or txn.waiting_on is None:
            # 等待者已被中止 / 已自行结束：跳过并继续处理队列里的下一个
            if lock is not None and waiter_tid in lock.waiters:
                lock.waiters.remove(waiter_tid)
            return self._on_lock_released(row_id)
        _, op, args = txn.waiting_on
        txn.waiting_on = None
        try:
            result = getattr(txn, op)(*args)
            if lock is not None and waiter_tid in lock.waiters:
                lock.waiters.remove(waiter_tid)
            self._record(waiter_tid, op, args, "resumed-ok", result)
        except ResourceBlocked as blk2:
            # 仍被阻塞（防御性，FIFO 下一般不会发生）：恢复现场，留在队首
            txn.waiting_on = (blk2.row_id, op, tuple(args))
            if lock is not None and waiter_tid not in lock.waiters:
                lock.waiters.appendleft(waiter_tid)
            self._record(
                waiter_tid, op, args, "waiting",
                f"唤醒后仍需等待行 {blk2.row_id!r}",
            )
        except EngineError as exc:
            # 等待结束但操作落定为错误（最典型：等到重复键）
            if lock is not None and waiter_tid in lock.waiters:
                lock.waiters.remove(waiter_tid)
            self._record(
                waiter_tid, op, args, "resumed-error",
                f"{type(exc).__name__}: {exc}",
            )

    # ------------------------------------------------------------------
    def check_deadlock(self):
        """死锁检测：有环则牺牲最年轻事务并唤醒其等待资源上的后续者。"""
        victim = self.engine.kill_on_deadlock()
        if victim is not None:
            self._record(
                victim, "<deadlock-abort>", (),
                "error", f"DeadlockError，事务 {victim!r} 已整体回滚",
            )
        return victim

    # ------------------------------------------------------------------
    def snapshot(self):
        """调试用：打印锁表、等待队列、各事务私有状态。"""
        t = self.engine.table
        lines = [f"== 引擎快照 =="]
        lines.append(f"已提交行: {t.rows}")
        lines.append(f"已提交索引: {t.unique_index}")
        lines.append(f"键预声明: {t.key_claims}")
        for row_id, lock in t.locks.items():
            lines.append(
                f"锁 {row_id}: owner={lock.owner}, 重入计数={lock.count}, "
                f"等待队列={list(lock.waiters)}"
            )
        for tid, txn in self.engine.txns.items():
            lines.append(
                f"{tid}: writeset={txn.writeset}, idx_local={txn.idx_local}, "
                f"持锁计数={txn.lock_counts}, 保存点={txn.savepoints}, "
                f"等待中={txn.waiting_on}"
            )
        return "\n".join(lines)
