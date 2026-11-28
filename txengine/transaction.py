"""事务对象：私有写集、undo 日志、保存点、可重入行锁、唯一索引 delta。

并发模型要点
------------
* 严格两阶段锁（Strict 2PL）：写操作拿行级 X 锁，锁一直持有到
  commit / 全量回滚；保存点回滚只释放"保存点之后"获取的那部分锁。
* 同一事务可多次操作同一行，锁按 **可重入计数** 管理，回滚逐层减计。
* 每个事务维护私有 ``writeset`` 与 ``idx_local``，提交时才原子合并进
  表的已提交数据，因此部分回滚后索引与行值天然保持一致（见模块末说明）。
"""

from .errors import (
    DuplicateKeyError,
    NotFoundError,
    ResourceBlocked,
    SavepointError,
)
from .table import ABSENT, TOMBSTONE


class UndoLock:
    """一次加锁的逆操作：把该行的重入计数减 1。"""

    def __init__(self, row_id):
        self.row_id = row_id
        self.kind = "lock"

    def apply_undo(self, txn):
        lock = txn.table.locks.get(self.row_id)
        # 防御：事务可能在等待状态下被外部中止（死锁牺牲者），
        # 此时锁对象可能已易主或不存在，没有属于本事务的持有可撤销
        if lock is None or lock.owner != txn.tid:
            txn.lock_counts.pop(self.row_id, None)
            return
        fully_released = lock.release_one(txn.tid)
        txn.lock_counts[self.row_id] -= 1
        if txn.lock_counts[self.row_id] == 0:
            del txn.lock_counts[self.row_id]
        if fully_released:
            txn.table.try_remove_lock(self.row_id)
            txn.engine._on_lock_released(self.row_id)


class UndoDML:
    """一条 insert / update / delete 的完整逆操作。

    行镜像与索引改动打包在同一条记录里，保证回滚时"行值"和"索引"
    一起还原，不会出现只回滚了一半的状态。

    参数
    ----
    old_key / new_key:
        操作前后的唯一键；插入前为 ABSENT，删除后为 TOMBSTONE。
    old_row / new_row:
        操作前后的整行镜像；插入前为 ABSENT，删除后为 TOMBSTONE。
    claimed_key:
        本操作登记到全局 ``key_claims`` 里的键（插入 / 改键值时有），
        回滚时需要撤销声明；没有则为 None。
    """

    def __init__(self, kind, row_id, old_key, new_key, old_row, new_row, claimed_key):
        self.kind = kind  # 'i' | 'u' | 'd'
        self.row_id = row_id
        self.old_key = old_key
        self.new_key = new_key
        self.old_row = old_row
        self.new_row = new_row
        self.claimed_key = claimed_key

    def apply_undo(self, txn):
        # 1) 还原行
        if self.old_row is ABSENT:
            # 插入被撤销：行彻底消失
            txn.writeset.pop(self.row_id, None)
        else:
            txn.writeset[self.row_id] = dict(self.old_row)

        # 2) 还原私有索引 delta。
        # 注意 old_key/new_key 两个键必须联动处理：撤销"改键"时，
        # 旧键恢复与新键撤销是一对，不能各自独立归一化，否则会把
        # "新键无墓碑、旧键误删"的不一致状态留下来。
        if self.old_key is not self.new_key:
            if self.old_key is ABSENT:
                # 撤销插入：新键的本地条目直接消失
                txn.idx_local.pop(self.new_key, None)
            elif self.new_key is TOMBSTONE:
                # 撤销删除：旧键重新指向该行；恰好等于已提交视图则归一化删除
                txn.idx_local[self.old_key] = self.row_id
                if txn.table.unique_index.get(self.old_key, ABSENT) == self.row_id:
                    del txn.idx_local[self.old_key]
            else:
                # 撤销"改了键"的更新：先判断新键上是否有墓碑覆盖，
                # 再清理新键、恢复旧键（顺序不能反，否则墓碑判断失真）
                new_has_tombstone = txn.idx_local.get(self.new_key, ABSENT) is TOMBSTONE
                txn.idx_local.pop(self.new_key, None)
                txn.idx_local[self.old_key] = self.row_id
                # 新键没有墓碑时，旧键必须留作显式 delta，不能归一化删除
                if (
                    not new_has_tombstone
                    and txn.table.unique_index.get(self.old_key, ABSENT) == self.row_id
                ):
                    del txn.idx_local[self.old_key]

        # 3) 撤销唯一键预声明
        if self.claimed_key is not None:
            txn.claimed_keys.discard(self.claimed_key)
            claim = txn.table.key_claims.get(self.claimed_key)
            if claim is not None and claim[1] == txn.tid:
                del txn.table.key_claims[self.claimed_key]


class Transaction:
    def __init__(self, tid, engine):
        self.tid = tid
        self.engine = engine
        self.table = engine.table

        # row_id -> 本事务视角下的最新行（TOMBSTONE 表示本事务已删）
        self.writeset = {}
        # key -> row_id / TOMBSTONE：本事务未提交的索引改动
        self.idx_local = {}
        # row_id -> 当前重入持锁次数（只记录自己持有的锁）
        self.lock_counts = {}
        # 本事务在 table.key_claims 里登记过的键
        self.claimed_keys = set()
        # undo 日志，UndoLock / UndoDML 按发生顺序排列
        self.undo_log = []
        # 保存点名 -> 当时的 undo_log 长度
        self.savepoints = {}
        # 调度器挂起状态：None 或 (row_id, 阻塞时的操作名, 操作参数)
        self.waiting_on = None
        self.status = "active"  # active | committed | aborted

    # ------------------------------------------------------------------
    # 锁
    # ------------------------------------------------------------------
    def _acquire_row_lock(self, row_id):
        """拿行级 X 锁（可重入）；拿不到就抛 ResourceBlocked 让调度器挂起。"""
        lock = self.table.ensure_lock(row_id)
        # 持有者重入：永远直接放行，不能被自己锁上的等待队列挡住
        #（部分回滚后锁对象会保留以承载等待者，此时持有者仍要继续修改）
        if lock.owner == self.tid:
            lock.acquire(self.tid)
            self.lock_counts[row_id] = self.lock_counts.get(row_id, 0) + 1
            self.undo_log.append(UndoLock(row_id))
            return
        # 唤醒重试：自己已在队首，先出队（必须在 FIFO 检查之前做，
        # 否则会把"队首的自己"误判成前面还有等待者）
        if self.tid in lock.waiters:
            if lock.waiters[0] != self.tid:
                raise ResourceBlocked(row_id, lock.owner)
            lock.waiters.popleft()
        elif lock.waiters:
            # FIFO：前面有别的等待者时，即便锁此刻空闲也排队，防止饥饿
            raise ResourceBlocked(row_id, lock.owner)
        if lock.held:
            raise ResourceBlocked(row_id, lock.owner)
        lock.acquire(self.tid)
        self.lock_counts[row_id] = self.lock_counts.get(row_id, 0) + 1
        self.undo_log.append(UndoLock(row_id))

    # ------------------------------------------------------------------
    # 读视图
    # ------------------------------------------------------------------
    def _visible_row(self, row_id):
        """返回事务视角下的活行；不存在 / 已删抛 NotFoundError。"""
        if row_id in self.writeset:
            row = self.writeset[row_id]
        else:
            row = self.table.rows.get(row_id, ABSENT)
        if row is ABSENT or row is TOMBSTONE:
            raise NotFoundError(f"行 {row_id!r} 不存在或已被删除")
        return dict(row)

    def get(self, row_id):
        return self._visible_row(row_id)

    def get_by_key(self, key):
        """按唯一键读：先查私有 delta，再查已提交索引。"""
        local = self.idx_local.get(key, ABSENT)
        if local is TOMBSTONE:
            raise NotFoundError(f"键 {key!r} 在本事务中已被删除")
        row_id = local if local is not ABSENT else self.table.unique_index.get(key, ABSENT)
        if row_id is ABSENT:
            raise NotFoundError(f"键 {key!r} 不存在")
        return row_id, self._visible_row(row_id)

    # ------------------------------------------------------------------
    # 唯一键冲突判定
    # ------------------------------------------------------------------
    def _resolve_free_key(self, key):
        """确认 key 可用于本事务插入 / 改键。

        三种结局：
        * 正常返回：键空闲（含本事务自己删掉 / 替换掉的键）；
        * ResourceBlocked：键被另一个活跃事务预占，或持键行正被其写锁
          锁定 —— 调用方挂到对应行的等待队列，对方结束后重试；
        * DuplicateKeyError：键已被提交数据稳定占用。
        """
        # 1) 其他事务的未提交预声明（插入 / 改键）。
        # 阻塞目标是"声明所在行"的锁，而不是调用方自己的新 row_id：
        # 这样唤醒重试时不会在自己的锁上产生 FIFO 自排队。
        claim = self.table.key_claims.get(key)
        if claim is not None and claim[1] != self.tid:
            claim_row, holder = claim
            self._block_on(claim_row, holder)
            return

        # 2) 本事务自己的索引 delta
        local = self.idx_local.get(key, ABSENT)
        if local is not ABSENT:
            if local is TOMBSTONE:
                return  # 本事务已删，键空闲
            raise DuplicateKeyError(key, local)

        # 3) 已提交索引
        committed_row = self.table.unique_index.get(key, ABSENT)
        if committed_row is ABSENT:
            return  # 从没出现过
        lock = self.table.locks.get(committed_row)
        if lock is not None and lock.held and lock.owner != self.tid:
            # 持键行正被别人改 / 删：等它的结局（提交删除则键释放，
            # 回滚则仍是稳定的重复键），不在此刻提前下重复键结论
            self._block_on(committed_row, lock.owner)
            return
        raise DuplicateKeyError(key, committed_row)

    def _block_on(self, row_id, holder):
        """统一的阻塞入口：目标锁必须已存在（持锁方先建锁，后登记声明）。"""
        if row_id not in self.table.locks:
            # 理论上不可达：持有方总是先拿锁再产生键声明
            raise RuntimeError(f"等待目标 {row_id!r} 上没有锁状态")
        raise ResourceBlocked(row_id, holder)

    # ------------------------------------------------------------------
    # DML
    # ------------------------------------------------------------------
    def _set_local_index(self, key, target):
        """写私有索引 delta，并做归一化：与已提交视图等价的条目立即删除。"""
        self.idx_local[key] = target
        if target is not TOMBSTONE and self.table.unique_index.get(key, ABSENT) == target:
            del self.idx_local[key]

    def insert(self, row_id, row):
        self._check_active()
        if not isinstance(row, dict) or self.table.key_col not in row:
            raise ValueError(f"行必须是包含唯一键列 {self.table.key_col!r} 的 dict")
        existing = self.writeset.get(row_id, ABSENT)
        if existing is not ABSENT and existing is not TOMBSTONE:
            from .errors import EngineError

            raise EngineError(f"行 {row_id!r} 在本事务中已存在，不能重复插入")
        key = row[self.table.key_col]
        self._resolve_free_key(key)
        self._acquire_row_lock(row_id)

        self.writeset[row_id] = dict(row)
        self._set_local_index(key, row_id)
        self.table.key_claims[key] = (row_id, self.tid)
        self.claimed_keys.add(key)
        self.undo_log.append(
            UndoDML("i", row_id, ABSENT, key, ABSENT, dict(row), key)
        )
        return row_id

    def update(self, row_id, changes):
        self._check_active()
        old_row = self._visible_row(row_id)
        self._acquire_row_lock(row_id)

        new_row = dict(old_row)
        new_row.update(changes)
        key_col = self.table.key_col
        old_key = old_row[key_col]
        new_key = new_row[key_col]

        claimed_key = None
        if old_key != new_key:
            self._resolve_free_key(new_key)
            # 索引搬家：新键本地指向本行，旧键本地置墓碑
            self._set_local_index(new_key, row_id)
            self._set_local_index(old_key, TOMBSTONE)
            self.table.key_claims[new_key] = (row_id, self.tid)
            self.claimed_keys.add(new_key)
            claimed_key = new_key

        self.writeset[row_id] = new_row
        self.undo_log.append(
            UndoDML(
                "u", row_id, old_key, new_key,
                dict(old_row), dict(new_row), claimed_key,
            )
        )
        return new_row

    def delete(self, row_id):
        self._check_active()
        old_row = self._visible_row(row_id)
        self._acquire_row_lock(row_id)

        old_key = old_row[self.table.key_col]
        self._set_local_index(old_key, TOMBSTONE)
        self.writeset[row_id] = TOMBSTONE
        self.undo_log.append(
            UndoDML(
                "d", row_id, old_key, TOMBSTONE,
                dict(old_row), TOMBSTONE, None,
            )
        )

    # ------------------------------------------------------------------
    # 保存点
    # ------------------------------------------------------------------
    def savepoint(self, name):
        self._check_active()
        if not isinstance(name, str) or not name:
            raise SavepointError("保存点名必须是非空字符串")
        # 同名保存点：标记移动到当前位置（与 SQL 语义一致）
        self.savepoints[name] = len(self.undo_log)
        return name

    def rollback_to(self, name):
        """部分回滚到保存点，返回被彻底释放（计数归零）的行锁列表。"""
        self._check_active()
        if name not in self.savepoints:
            raise SavepointError(f"保存点 {name!r} 不存在")
        marker = self.savepoints[name]
        released = []
        while len(self.undo_log) > marker:
            rec = self.undo_log.pop()
            if rec.kind == "lock":
                rec.apply_undo(self)
                # 锁已无主 = 重入计数归零、外层不再占用（可能仍有等待者，
                # 锁对象保留以承载 FIFO 队列，回调会去唤醒队首）
                lock = self.table.locks.get(rec.row_id)
                if lock is None or lock.owner is None:
                    released.append(rec.row_id)
            else:
                rec.apply_undo(self)
        # 丢弃该保存点及其之后建立的保存点
        for sp in [n for n, m in self.savepoints.items() if m >= marker]:
            del self.savepoints[sp]
        self.waiting_on = None
        return released

    # ------------------------------------------------------------------
    # 提交 / 全量回滚
    # ------------------------------------------------------------------
    def commit(self):
        self._check_active()
        table = self.table
        # 1) 行数据合并
        for row_id, row in self.writeset.items():
            if row is TOMBSTONE:
                table.rows.pop(row_id, None)
            else:
                table.rows[row_id] = dict(row)
        # 2) 唯一索引合并（与行数据在临界区内一次性生效）
        for key, target in self.idx_local.items():
            if target is TOMBSTONE:
                table.unique_index.pop(key, None)
            else:
                table.unique_index[key] = target
        # 3) 撤销预声明、释放全部行锁
        for key in self.claimed_keys:
            claim = table.key_claims.get(key)
            if claim is not None and claim[1] == self.tid:
                del table.key_claims[key]
        released = self._release_all_locks()
        self.status = "committed"
        self.engine._on_txn_finish(self)
        return released

    def abort(self):
        """全量回滚：undo 日志倒着放完，再清理事务状态。"""
        self._check_active()
        # 若中止时正在等待，先从等待队列摘除自己，避免唤醒到死事务
        if self.waiting_on is not None:
            row_id = self.waiting_on[0]
            lock = self.table.locks.get(row_id)
            if lock is not None and self.tid in lock.waiters:
                lock.waiters.remove(self.tid)
            self.waiting_on = None
        # 复用部分回滚机制，marker = 0，逐个撤销
        released = []
        while self.undo_log:
            rec = self.undo_log.pop()
            if rec.kind == "lock":
                rec.apply_undo(self)
                lock = self.table.locks.get(rec.row_id)
                if lock is None or lock.owner is None:
                    released.append(rec.row_id)
            else:
                rec.apply_undo(self)
        for key in list(self.claimed_keys):
            claim = self.table.key_claims.get(key)
            if claim is not None and claim[1] == self.tid:
                del self.table.key_claims[key]
        self.claimed_keys.clear()
        self.writeset.clear()
        self.idx_local.clear()
        self.savepoints.clear()
        self.waiting_on = None
        self.status = "aborted"
        self.engine._on_txn_finish(self)
        return released

    def _release_all_locks(self):
        released = []
        for row_id in list(self.lock_counts.keys()):
            lock = self.table.locks.get(row_id)
            if lock is None:
                continue
            while lock.count > 0:
                if lock.release_one(self.tid):
                    released.append(row_id)
            # 有等待者时保留锁对象承载队列，无等待者才删除
            self.table.try_remove_lock(row_id)
        self.lock_counts.clear()
        # 与 undo 路径保持一致：每把彻底释放的锁都通知等待者
        for row_id in released:
            self.engine._on_lock_released(row_id)
        return released

    # ------------------------------------------------------------------
    def _check_active(self):
        if self.status != "active":
            raise SavepointError(f"事务 {self.tid!r} 已 {self.status}，不能再操作")

    def __repr__(self):
        return (
            f"Transaction({self.tid!r}, status={self.status!r}, "
            f"locks={dict(self.lock_counts)}, savepoints={list(self.savepoints)})"
        )
