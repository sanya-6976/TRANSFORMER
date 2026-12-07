"""Hardware thermal, memory, VRAM, and disk safeguards for Phase 17."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import torch


class HardwareSafetyStopError(RuntimeError):
    """Raised when a mandatory laptop health or monitoring condition triggers."""

    def __init__(self, reasons, snapshot=None):
        self.reasons = list(reasons)
        self.snapshot = snapshot
        super().__init__(
            "Hardware safety stop triggered: " + "; ".join(self.reasons)
        )


@dataclass(frozen=True)
class HardwareSafetyThresholds:
    """Operating targets and hard automatic stop thresholds."""

    vram_pct_target: float = 80.0
    ram_pct_target: float = 75.0
    gpu_temp_target_c: float = 80.0
    cpu_temp_target_c: float = 85.0
    disk_free_gib_target: float = 20.0

    gpu_temp_stop_c: float = 85.0
    cpu_temp_stop_c: float = 90.0
    ram_pct_stop: float = 90.0
    vram_pct_stop: float = 90.0
    disk_free_gib_stop: float = 10.0
    stop_on_thermal_throttle: bool = True
    stop_on_monitoring_unavailable: bool = True

    @classmethod
    def from_registry_dict(cls, raw):
        if not raw:
            return cls()
        targets = raw.get("targets", {})
        stops = raw.get("stop_conditions", {})
        return cls(
            vram_pct_target=float(targets.get("vram_pct_below", 80.0)),
            ram_pct_target=float(targets.get("ram_pct_below", 75.0)),
            gpu_temp_target_c=float(targets.get("gpu_temp_c_below", 80.0)),
            cpu_temp_target_c=float(targets.get("cpu_temp_c_below", 85.0)),
            disk_free_gib_target=float(targets.get("disk_free_gib_min", 20.0)),
            gpu_temp_stop_c=float(stops.get("gpu_temp_c_stop", 85.0)),
            cpu_temp_stop_c=float(stops.get("cpu_temp_c_stop", 90.0)),
            ram_pct_stop=float(stops.get("ram_pct_stop", 90.0)),
            vram_pct_stop=float(stops.get("vram_pct_stop", 90.0)),
            disk_free_gib_stop=float(stops.get("disk_free_gib_stop", 10.0)),
            stop_on_thermal_throttle=bool(
                stops.get("stop_on_thermal_throttle", True)
            ),
            stop_on_monitoring_unavailable=bool(
                stops.get("stop_on_monitoring_unavailable", True)
            ),
        )


@dataclass
class TelemetrySnapshot:
    timestamp_utc: str
    gpu_temp_c: float | None
    vram_used_mib: float | None
    vram_total_mib: float | None
    vram_pct: float | None
    gpu_thermal_throttling: bool | None
    cpu_temp_c: float | None
    cpu_sensor_name: str | None
    ram_used_pct: float
    ram_avail_gib: float
    disk_free_gib: float
    warnings: list[str] = field(default_factory=list)
    stop_reasons: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def probe_nvidia_smi():
    """Return GPU temperature, VRAM MiB used/total, and thermal throttle status."""
    result = subprocess.run(
        [
            "nvidia-smi",
            (
                "--query-gpu=temperature.gpu,memory.used,memory.total,"
                "clocks_throttle_reasons.hw_thermal_slowdown,"
                "clocks_throttle_reasons.sw_thermal_slowdown"
            ),
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi returned no GPU telemetry rows")
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 5:
        raise RuntimeError(f"Unexpected nvidia-smi output: {lines[0]!r}")
    gpu_temp_c = float(parts[0])
    vram_used_mib = float(parts[1])
    vram_total_mib = float(parts[2])
    hw_throttle = parts[3].lower() == "active"
    sw_throttle = parts[4].lower() == "active"
    return {
        "gpu_temp_c": gpu_temp_c,
        "vram_used_mib": vram_used_mib,
        "vram_total_mib": vram_total_mib,
        "gpu_thermal_throttling": bool(hw_throttle or sw_throttle),
    }


def probe_cpu_thermal_zone():
    """Return Windows ACPI thermal zone temperature in Celsius without admin."""
    cmd = (
        "(Get-CimInstance -Namespace root/cimv2 "
        "-ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation "
        "| Select-Object -ExpandProperty HighPrecisionTemperature "
        "| Measure-Object -Maximum).Maximum"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True,
        text=True,
        timeout=8,
        check=True,
    )
    raw_value = result.stdout.strip()
    if not raw_value:
        raise RuntimeError("Windows ThermalZoneInformation returned empty output")
    cpu_temp_c = float(raw_value) / 10.0 - 273.15
    return {
        "cpu_temp_c": round(cpu_temp_c, 2),
        "cpu_sensor_name": "Win32_ThermalZoneInformation",
    }


def probe_system_ram():
    """Return physical RAM utilization percent and available GiB."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    used_pct = 100.0 * (status.ullTotalPhys - status.ullAvailPhys) / status.ullTotalPhys
    avail_gib = status.ullAvailPhys / (1024**3)
    return {
        "ram_used_pct": round(float(used_pct), 2),
        "ram_avail_gib": round(float(avail_gib), 2),
    }


def probe_disk_free(path):
    """Return free disk space in GiB for the target path."""
    target = Path(path)
    probe_target = target if target.exists() else Path(".")
    usage = shutil.disk_usage(probe_target)
    return float(usage.free / (1024**3))


class HardwareSafetyMonitor:
    """Monitors laptop GPU/CPU thermals, VRAM, RAM, and disk thresholds."""

    def __init__(
        self,
        thresholds=None,
        require_gpu=True,
        poll_interval_seconds=15.0,
        gpu_probe=probe_nvidia_smi,
        cpu_probe=probe_cpu_thermal_zone,
        ram_probe=probe_system_ram,
        disk_probe=probe_disk_free,
    ):
        self.thresholds = thresholds or HardwareSafetyThresholds()
        self.require_gpu = require_gpu
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.gpu_probe = gpu_probe
        self.cpu_probe = cpu_probe
        self.ram_probe = ram_probe
        self.disk_probe = disk_probe
        self._last_heavy_poll_monotonic = None
        self._cached_gpu = None
        self._cached_cpu = None
        self.latest_snapshot = None

    def _collect_snapshot(self, disk_path, force_poll=False):
        now_m = time.monotonic()
        need_heavy_poll = (
            force_poll
            or self._last_heavy_poll_monotonic is None
            or (now_m - self._last_heavy_poll_monotonic) >= self.poll_interval_seconds
        )

        stop_reasons = []
        warnings = []

        # Fast probes (RAM & Disk) every check
        probe_errors = (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        )
        try:
            ram_info = self.ram_probe()
            ram_used_pct = float(ram_info["ram_used_pct"])
            ram_avail_gib = float(ram_info["ram_avail_gib"])
        except probe_errors as exc:
            ram_used_pct = float("nan")
            ram_avail_gib = 0.0
            if self.thresholds.stop_on_monitoring_unavailable:
                stop_reasons.append(f"RAM monitoring unavailable: {exc}")

        try:
            disk_free_gib = float(self.disk_probe(disk_path))
        except probe_errors as exc:
            disk_free_gib = 0.0
            if self.thresholds.stop_on_monitoring_unavailable:
                stop_reasons.append(f"Disk monitoring unavailable: {exc}")

        if need_heavy_poll:
            if self.require_gpu:
                try:
                    self._cached_gpu = self.gpu_probe()
                except probe_errors as exc:
                    self._cached_gpu = None
                    if self.thresholds.stop_on_monitoring_unavailable:
                        stop_reasons.append(
                            f"GPU monitoring unavailable: {exc}"
                        )
            try:
                self._cached_cpu = self.cpu_probe()
            except probe_errors as exc:
                self._cached_cpu = None
                if self.thresholds.stop_on_monitoring_unavailable:
                    stop_reasons.append(f"CPU thermal monitoring unavailable: {exc}")
            self._last_heavy_poll_monotonic = now_m

        gpu_temp_c = None
        vram_used_mib = None
        vram_total_mib = None
        vram_pct = None
        gpu_throttling = None

        if self._cached_gpu is not None:
            gpu_temp_c = float(self._cached_gpu["gpu_temp_c"])
            vram_used_mib = float(self._cached_gpu["vram_used_mib"])
            vram_total_mib = float(self._cached_gpu["vram_total_mib"])
            gpu_throttling = bool(self._cached_gpu["gpu_thermal_throttling"])

            # Include PyTorch live CUDA utilization only when using real nvidia-smi
            if self.gpu_probe is probe_nvidia_smi and torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(0)
                torch_used_mib = (total_b - free_b) / (1024**2)
                vram_total_mib = max(vram_total_mib, total_b / (1024**2))
                vram_used_mib = max(vram_used_mib, torch_used_mib)

            vram_pct = (
                100.0 * vram_used_mib / vram_total_mib
                if vram_total_mib > 0
                else None
            )

        cpu_temp_c = None
        cpu_sensor_name = None
        if self._cached_cpu is not None:
            cpu_temp_c = float(self._cached_cpu["cpu_temp_c"])
            cpu_sensor_name = str(self._cached_cpu.get("cpu_sensor_name", "CPU"))

        th = self.thresholds
        if gpu_temp_c is not None:
            if gpu_temp_c >= th.gpu_temp_stop_c:
                stop_reasons.append(
                    f"GPU temperature {gpu_temp_c:.1f}C reached stop limit {th.gpu_temp_stop_c:.1f}C"
                )
            elif gpu_temp_c >= th.gpu_temp_target_c:
                warnings.append(
                    f"GPU temperature {gpu_temp_c:.1f}C exceeded target {th.gpu_temp_target_c:.1f}C"
                )

        if cpu_temp_c is not None:
            if cpu_temp_c >= th.cpu_temp_stop_c:
                stop_reasons.append(
                    f"CPU temperature {cpu_temp_c:.1f}C reached stop limit {th.cpu_temp_stop_c:.1f}C"
                )
            elif cpu_temp_c >= th.cpu_temp_target_c:
                warnings.append(
                    f"CPU temperature {cpu_temp_c:.1f}C exceeded target {th.cpu_temp_target_c:.1f}C"
                )

        if vram_pct is not None:
            if vram_pct >= th.vram_pct_stop:
                stop_reasons.append(
                    f"VRAM usage {vram_pct:.1f}% reached stop limit {th.vram_pct_stop:.1f}%"
                )
            elif vram_pct >= th.vram_pct_target:
                warnings.append(
                    f"VRAM usage {vram_pct:.1f}% exceeded target {th.vram_pct_target:.1f}%"
                )

        if math.isfinite(ram_used_pct):
            if ram_used_pct >= th.ram_pct_stop:
                stop_reasons.append(
                    f"System RAM {ram_used_pct:.1f}% reached stop limit {th.ram_pct_stop:.1f}%"
                )
            elif ram_used_pct >= th.ram_pct_target:
                warnings.append(
                    f"System RAM {ram_used_pct:.1f}% exceeded target {th.ram_pct_target:.1f}%"
                )

        if disk_free_gib < th.disk_free_gib_stop and "Disk monitoring unavailable" not in " ".join(stop_reasons):
            stop_reasons.append(
                f"Available disk {disk_free_gib:.2f} GiB fell below stop limit {th.disk_free_gib_stop:.1f} GiB"
            )
        elif disk_free_gib < th.disk_free_gib_target:
            warnings.append(
                f"Available disk {disk_free_gib:.2f} GiB below target {th.disk_free_gib_target:.1f} GiB"
            )

        if th.stop_on_thermal_throttle and gpu_throttling:
            stop_reasons.append("GPU thermal throttling active")

        return TelemetrySnapshot(
            timestamp_utc=datetime.now(UTC).isoformat(),
            gpu_temp_c=gpu_temp_c,
            vram_used_mib=round(vram_used_mib, 2) if vram_used_mib is not None else None,
            vram_total_mib=round(vram_total_mib, 2) if vram_total_mib is not None else None,
            vram_pct=round(vram_pct, 2) if vram_pct is not None else None,
            gpu_thermal_throttling=gpu_throttling,
            cpu_temp_c=cpu_temp_c,
            cpu_sensor_name=cpu_sensor_name,
            ram_used_pct=ram_used_pct,
            ram_avail_gib=ram_avail_gib,
            disk_free_gib=round(disk_free_gib, 2),
            warnings=warnings,
            stop_reasons=stop_reasons,
        )

    def check(self, disk_path=".", force_poll=False):
        """Sample telemetry and raise HardwareSafetyStopError on any stop condition."""
        snapshot = self._collect_snapshot(disk_path=disk_path, force_poll=force_poll)
        self.latest_snapshot = snapshot
        if snapshot.stop_reasons:
            raise HardwareSafetyStopError(snapshot.stop_reasons, snapshot=snapshot)
        return snapshot
