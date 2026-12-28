"""The report's libraries, read from the disk by another process before this one.

Reading a series imports the PDF report's modules, and with them scipy, matplotlib and
pyarrow. On a Munich node that has not read them yet that took over two minutes (28
December 2026, cpusrv05 and cpusrv08, from Lustre), and the server answered nothing
meanwhile, not even the page's poll: Python holds its lock while a compiled library is
loaded. So a child process imports them first, which costs this server nothing, and the
node then keeps the files in memory; the same imports here take a second or two. A
request that needs them waits for the child; every other one is answered at once.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time

MODULES = (
    "tomobear.reports.collect",
    "tomobear.reports.pdf",
    "tomobear.reports.classification",
    "tomobear.reports.classification_reader",
    "pyarrow.parquet",
    "pyarrow.compute",
)
LIMIT_SECONDS = 900.0


class Programs:
    def __init__(self, modules: tuple[str, ...] = MODULES) -> None:
        self.modules = modules
        self.seconds: float | None = None
        self.problem: str | None = None
        self._ready = threading.Event()
        threading.Thread(target=self._read, name="programs", daemon=True).start()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def wait(self) -> None:
        self._ready.wait(LIMIT_SECONDS)

    def _read(self) -> None:
        began = time.monotonic()
        try:
            done = subprocess.run([sys.executable, "-c", "import " + ", ".join(self.modules)],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=LIMIT_SECONDS, check=False)
            if done.returncode:
                self.problem = (done.stderr.strip().splitlines() or ["it said nothing"])[-1]
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.problem = str(exc)
        finally:  # not read: the imports happen here, slower, and say what is wrong
            self.seconds = time.monotonic() - began
            self._ready.set()
        print(f"  the report's libraries read in {self.seconds:.0f} s"
              + (f", with a problem: {self.problem}" if self.problem else ""), flush=True)
