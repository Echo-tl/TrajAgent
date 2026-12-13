import os
import signal
import subprocess
from contextlib import contextmanager
from time import monotonic, sleep


class ExecutionError(RuntimeError):
    def __init__(self, kind, detail):
        super().__init__(detail)
        self.kind = kind
        self.artifacts = {}


class EnvRunner:
    def __init__(self, state):
        self.state = state
        self.deadline = monotonic() + (state.config.total_seconds or float("inf"))

    def remaining(self):
        return self.deadline - monotonic()

    @contextmanager
    def gpu_lock(self):
        config = self.state.config
        if config.gpu_id is None:
            yield
            return
        if os.name != "posix":
            raise ExecutionError("runtime_error", "GPU execution requires Linux or WSL.")
        import fcntl

        lock_path = config.runs_dir.resolve() / f".gpu-{config.gpu_id}.lock"
        with lock_path.open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remaining = self.remaining()
                    if remaining <= 0:
                        raise ExecutionError("timeout", "Run budget expired while waiting for GPU.")
                    sleep(min(0.2, remaining))
            yield

    def run(self, arguments, cwd, environment, log, *, train=False):
        config = self.state.config
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as stream:
            try:
                process = subprocess.Popen(
                    [str(config.python), *map(str, arguments)], cwd=cwd,
                    env=environment, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=os.name == "posix",
                )
            except OSError as error:
                raise ExecutionError("runtime_error", str(error)) from error
            try:
                timeout = min(config.timeout_seconds, self.remaining()) if train and config.timeout_seconds else self.remaining()
                process.wait(timeout=None if timeout == float("inf") else max(0, timeout))
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
                if isinstance(error, KeyboardInterrupt):
                    raise
                raise ExecutionError("timeout", "Process exceeded its time budget. " + self.tail(log)) from error
        if process.returncode:
            tail = self.tail(log)
            kind = "oom" if "out of memory" in tail.lower() else "runtime_error"
            raise ExecutionError(kind, f"Process exited with {process.returncode}. {tail}")

    @staticmethod
    def tail(log):
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 1500))
            return stream.read().decode("utf-8", errors="replace").strip()
