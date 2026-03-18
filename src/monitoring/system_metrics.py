"""
System metrics for VoiceAgentAI.
CPU, RAM, and optional GPU usage using psutil.
"""
from typing import Dict, Optional

try:
    import psutil
except ImportError:
    psutil = None


def get_cpu_usage() -> float:
    """CPU usage as percentage (0-100)."""
    if not psutil:
        return 0.0
    return float(psutil.cpu_percent(interval=0.1))


def get_memory_usage() -> float:
    """Memory usage as percentage (0-100)."""
    if not psutil:
        return 0.0
    return float(psutil.virtual_memory().percent)


def get_memory_used_mb() -> float:
    """Used memory in MB."""
    if not psutil:
        return 0.0
    return psutil.virtual_memory().used / (1024 * 1024)


def get_gpu_usage() -> Optional[float]:
    """
    GPU usage if available (nvidia-smi or similar).
    Returns percentage or None if not available.
    """
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip().split("\n")[0].strip())
    except Exception:
        pass
    return None


def get_system_metrics() -> Dict[str, float]:
    """Return dict of system metrics for dashboards."""
    m = {
        "cpu_percent": get_cpu_usage(),
        "memory_percent": get_memory_usage(),
        "memory_used_mb": get_memory_used_mb(),
    }
    gpu = get_gpu_usage()
    if gpu is not None:
        m["gpu_percent"] = gpu
    return m
