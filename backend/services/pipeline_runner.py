import subprocess
import threading
import uuid

import config
from services import ml_assets

_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def _run(job_id: str, script_path: str, args: list[str] | None = None):
    with _lock:
        _jobs[job_id]["status"] = "running"

    try:
        proc = subprocess.run(
            [config.PYTHON_EXECUTABLE, script_path, *(args or [])],
            cwd=config.BASE_DIR,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        stdout_tail = "\n".join((proc.stdout or "").splitlines()[-30:])
        stderr_tail = "\n".join((proc.stderr or "").splitlines()[-30:])
        with _lock:
            _jobs[job_id].update({
                "status": "done" if proc.returncode == 0 else "error",
                "returncode": proc.returncode,
                "stdout_tail": stdout_tail or stderr_tail,
            })
    except Exception as e:
        with _lock:
            _jobs[job_id].update({"status": "error", "returncode": -1, "stdout_tail": str(e)})
    finally:
        ml_assets.clear_cache()


def start_job(script_path: str, args: list[str] | None = None, job_id: str | None = None) -> str:
    job_id = job_id or str(uuid.uuid4())
    _jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "returncode": None,
        "stdout_tail": "",
        "started_at": None,
        "finished_at": None,
        "_script_path": script_path,
    }
    thread = threading.Thread(target=_run, args=(job_id, script_path, args), daemon=True)
    thread.start()
    return job_id


def get_status(job_id: str) -> dict | None:
    job = _jobs.get(job_id)
    if job is None:
        return None
    return {k: v for k, v in job.items() if not k.startswith("_")}


def get_script_path(job_id: str) -> str | None:
    job = _jobs.get(job_id)
    return job.get("_script_path") if job else None
