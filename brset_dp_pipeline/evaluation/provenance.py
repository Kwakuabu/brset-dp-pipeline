"""Run provenance capture: git commit, timestamp, package versions,
platform. Attached to every run's saved artifacts (Repository
engineering requirements > Logging and provenance).
"""

import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy
import pandas
import sklearn


def get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def capture_environment() -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
