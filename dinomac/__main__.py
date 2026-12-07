"""``python -m dinomac <command>``.

Windows defaults to a legacy code page for files and pipes. The master prompt requires
``PYTHONUTF8=1`` and ``MPLBACKEND=Agg``; if the interpreter was started without UTF-8 mode, this
shim re-runs itself once with the right environment and forwards the exit code.
"""

import os
import subprocess
import sys


def _run() -> int:
    if not sys.flags.utf8_mode and os.environ.get("DINOMAC_NO_REEXEC") != "1":
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env.setdefault("MPLBACKEND", "Agg")
        env["DINOMAC_NO_REEXEC"] = "1"
        return subprocess.call([sys.executable, "-m", "dinomac", *sys.argv[1:]], env=env)
    from .cli import main

    return main()


if __name__ == "__main__":
    sys.exit(_run())
