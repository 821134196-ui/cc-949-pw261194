"""引擎对外抛出的异常类型。"""


class EngineError(Exception):
    """所有引擎异常的基类。"""


class NotFoundError(EngineError):
    """读取 / 修改 / 删除的行在事务视图中不存在。"""


class DuplicateKeyError(EngineError):
    """唯一键冲突已"落定"（冲突方已提交，或冲突的是已提交数据）。"""

    def __init__(self, key, row_id):
        super().__init__(f"唯一键 {key!r} 已被行 {row_id!r} 占用")
        self.key = key
        self.row_id = row_id


class SavepointError(EngineError):
    """保存点不存在或事务状态不允许该操作。"""


class DeadlockError(EngineError):
    """等待图出现环，当前事务被选为牺牲者整体回滚。"""

    def __init__(self, tid, cycle):
        super().__init__(f"事务 {tid!r} 因死锁被中止，环: {' -> '.join(cycle)}")
        self.tid = tid
        self.cycle = cycle


class ResourceBlocked(EngineError):
    """内部信号：请求的行锁被其他事务持有，调用方应进入等待队列。

    引擎本身不做调度；调度器（Scheduler）捕获该异常并把事务挂起，
    锁释放后再带着原来的操作参数重试。
    """

    def __init__(self, row_id, holder):
        super().__init__(f"行 {row_id!r} 被事务 {holder!r} 锁定")
        self.row_id = row_id
        self.holder = holder
