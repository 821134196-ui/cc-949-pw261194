"""引擎门面：建表、开事务、维护活跃事务注册表与锁释放回调。

引擎本身不包含任何调度逻辑：直接调用事务方法时，拿不到锁会立刻抛
``ResourceBlocked``。并发推进由 :mod:`txengine.scheduler` 负责，
两者通过回调 ``_on_lock_released`` / ``_on_txn_finish`` 解耦。
"""

from .errors import DeadlockError
from .table import Table
from .transaction import Transaction


class Engine:
    def __init__(self, table_name="t", key_col="k"):
        self.table = Table(table_name, key_col)
        self.txns = {}          # tid -> Transaction
        self._seq = 0
        # 锁释放监听器：调度器注册的回调 (row_id) -> None
        self._lock_listeners = []

    def on_lock_released(self, fn):
        self._lock_listeners.append(fn)

    def _on_lock_released(self, row_id):
        for fn in self._lock_listeners:
            fn(row_id)

    def _on_txn_finish(self, txn):
        self.txns.pop(txn.tid, None)

    # ------------------------------------------------------------------
    def begin(self, tid=None):
        if tid is None:
            self._seq += 1
            tid = f"t{self._seq}"
        if tid in self.txns:
            raise ValueError(f"事务 {tid!r} 已存在")
        txn = Transaction(tid, self)
        self.txns[tid] = txn
        return txn

    # 便捷转发：engine.commit(txn) 等价于 txn.commit()
    def commit(self, txn):
        return txn.commit()

    def abort(self, txn):
        return txn.abort()

    # ------------------------------------------------------------------
    # 等待图（供调度器做死锁检测）
    # ------------------------------------------------------------------
    def wait_for_graph(self):
        """返回等待边：txn -> 它正等待的持锁事务。"""
        edges = {}
        for txn in self.txns.values():
            if txn.waiting_on is not None:
                row_id = txn.waiting_on[0]
                lock = self.table.locks.get(row_id)
                if lock is not None and lock.held:
                    edges[txn.tid] = lock.owner
        return edges

    def detect_deadlock(self):
        """环检测；有环则返回环上的事务 id 列表，否则 None。"""
        graph = self.wait_for_graph()
        color = {}  # 0=白 1=灰 2=黑
        stack = []

        def dfs(node):
            color[node] = 1
            stack.append(node)
            nxt = graph.get(node)
            if nxt is not None:
                c = color.get(nxt, 0)
                if c == 1:
                    return stack[stack.index(nxt):] + [nxt]
                if c == 0:
                    found = dfs(nxt)
                    if found:
                        return found
            stack.pop()
            color[node] = 2
            return None

        for node in graph:
            if color.get(node, 0) == 0:
                cycle = dfs(node)
                if cycle:
                    return cycle
        return None

    def kill_on_deadlock(self):
        """检测到死锁则中止环上最新的事务，返回被中止的 tid；否则 None。"""
        cycle = self.detect_deadlock()
        if not cycle:
            return None
        # 牺牲者：环上 undo 日志最短（最年轻、代价最小）的事务
        victim = min(cycle[:-1], key=lambda t: len(self.txns[t].undo_log))
        self.txns[victim].abort()
        return victim
