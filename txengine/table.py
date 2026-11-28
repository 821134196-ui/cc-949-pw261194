"""已提交的数据表与唯一索引（共享状态）。

引擎里有两份"索引"：

* 本表内的 ``unique_index``：**已提交** 的 key -> row_id 映射，所有事务可见；
* 每个事务私有 ``idx_local``：本事务尚未提交的索引改动（见 transaction.py）。

唯一键检查必须同时看这两处，再加上其他事务挂在锁上的"预声明" key，
才能拦住"两个未提交事务插同一个键"这类只靠已提交索引发现不了的冲突。
"""

from collections import deque

# key 在本事务里被删掉 / 被新值替换前的"占位哨兵"
TOMBSTONE = object()
# key 从未出现过（区别于值本身可能为 None 的情况）
ABSENT = object()


class Table:
    def __init__(self, name, key_col):
        self.name = name
        # 作为唯一键的列名
        self.key_col = key_col
        # row_id -> 已提交行 dict
        self.rows = {}
        # 已提交唯一索引：key -> row_id
        self.unique_index = {}
        # 行锁表：row_id -> LockState
        self.locks = {}
        # 其他事务对"尚未提交进 unique_index 的 key"的占用声明：
        # key -> (row_id, txn_id)
        # 插入预占、更新改 key 预占都登记在这里，提交 / 回滚时撤销。
        self.key_claims = {}

    # ---- 行锁原语 ----------------------------------------------------
    def get_lock(self, row_id):
        return self.locks.get(row_id)

    def ensure_lock(self, row_id):
        lock = self.locks.get(row_id)
        if lock is None:
            lock = LockState(row_id)
            self.locks[row_id] = lock
        return lock

    def try_remove_lock(self, row_id):
        """无主且没有等待者时才删除锁对象；返回是否删除。

        计数归零但队列里还有等待者时必须保留锁对象：它承载着 FIFO
        等待队列，一旦删除，后续加锁者会新建一把空锁，排队信息全丢。
        """
        lock = self.locks.get(row_id)
        if lock is not None and lock.count == 0 and not lock.waiters:
            del self.locks[row_id]
            return True
        return False


class LockState:
    """一行上的排他锁状态。

    同一个事务可以在保存点内外多次操作同一行，因此用 **可重入计数**
    而不是布尔值：持有次数 = 该事务针对该行还没被回滚掉的加锁次数。
    保存点回滚到外层后计数可能从 2 降回 1 —— 锁仍被外层修改占用，
    不能放给等待者；只有计数归 0（锁对象被删除）才是真正释放。
    """

    def __init__(self, row_id):
        self.row_id = row_id
        self.owner = None
        self.count = 0
        # 等待队列：deque 元素为 txn_id，严格 FIFO
        self.waiters = deque()

    @property
    def held(self):
        return self.owner is not None

    def acquire(self, txn_id):
        """加锁（含重入）。调用前需确认资源可用 / 自己是队首。"""
        if self.owner is None:
            self.owner = txn_id
        elif self.owner != txn_id:
            raise RuntimeError(f"锁 {self.row_id!r} 属于 {self.owner!r}，不能重授给 {txn_id!r}")
        self.count += 1

    def release_one(self, txn_id):
        """释放一次持有。返回是否彻底释放（计数归零、无主）。"""
        if self.owner != txn_id:
            raise RuntimeError(f"事务 {txn_id!r} 不持有锁 {self.row_id!r}")
        self.count -= 1
        if self.count == 0:
            self.owner = None
            return True
        return False
