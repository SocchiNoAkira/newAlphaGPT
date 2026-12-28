"""Unified command-line interface for newAlphaGPT core_platform + all specialist tracks.

Training policy:
  - Local CPU training is permanently removed.
  - `train` strictly requires a Google Colab CUDA GPU (`--device cuda`).
  - Local hosts still support `freeze-data`, `pack-colab`, `import-colab`, `run-daily`, and `dashboard`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

from dotenv import load_dotenv

from core_platform.colab_sync import import_colab_results, pack_colab_bundle, pack_colab_results
from core_platform.paths import PROJECT_ROOT
from core_platform.registry import discover_tracks
from core_platform.scheduler import run_daily_cycle
from core_platform.trainer_base import get_gpu_runtime_profile, require_cuda_device

# Schedule heaviest tracks first to eliminate straggler tail latency on parallel Colab GPU runs.
TRACK_COST_ORDER = [
    "ashare_stocks",
    "etf_sector_cn",
    "etf_global_macro",
    "us_hk_etf",
    "all_weather",
    "cb_enhance",
    "fund_dca",
    "bond_duration",
    "gold_macro",
]


def _sort_targets_longest_first(targets: list[str]) -> list[str]:
    rank = {tid: i for i, tid in enumerate(TRACK_COST_ORDER)}
    return sorted(targets, key=lambda t: (rank.get(t, 99), t))


def _start_gpu_monitor(stop_event: threading.Event, active_counter: list[int], total_targets: int) -> threading.Thread:
    def _loop() -> None:
        while not stop_event.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                ).strip().splitlines()
                if out:
                    parts = [p.strip() for p in out[0].split(",")]
                    if len(parts) >= 4:
                        print(
                            f"[GPU Monitor] util={parts[0]}% | vram={parts[1]}/{parts[2]}MB | "
                            f"power={parts[3]}W | active={active_counter[0]}/{total_targets}",
                            flush=True,
                        )
            except Exception:
                pass
            stop_event.wait(10.0)

    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return th


def _run_tracks_parallel(
    targets: list[str],
    seed: int,
    seeds: int,
    steps: int,
    device: str,
    max_parallel: int,
    gpu_monitor: bool = False,
) -> int:
    """Spawn clean CUDA-isolated child processes to train multiple tracks concurrently on Colab GPU."""
    queue = _sort_targets_longest_first(targets)
    total_targets = len(queue)
    eff_parallel = min(max(1, max_parallel), total_targets)
    running: list[tuple[str, subprocess.Popen, float]] = []
    failures: list[str] = []

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    child_env["NEWALPHAGPT_GPU_WORKERS"] = str(eff_parallel)

    active_counter = [0]
    stop_evt = threading.Event()
    mon_th = _start_gpu_monitor(stop_evt, active_counter, total_targets) if gpu_monitor else None

    try:
        while queue or running:
            while queue and len(running) < eff_parallel:
                tid = queue.pop(0)
                cmd = [
                    sys.executable, "-u", "-m", "core_platform.cli", "train",
                    "--track", tid, "--seed", str(seed), "--seeds", str(seeds),
                    "--steps", str(steps), "--device", device, "--parallel-tracks", "1",
                ]
                print(f"[Parallel] Launching track '{tid}' on {device} (workers={eff_parallel}) ...", flush=True)
                proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=child_env)
                running.append((tid, proc, time.perf_counter()))
                active_counter[0] = len(running)

            still_running = []
            for tid, proc, t0 in running:
                ret = proc.poll()
                if ret is None:
                    still_running.append((tid, proc, t0))
                else:
                    elapsed = time.perf_counter() - t0
                    if ret == 0:
                        print(f"[Parallel] Track '{tid}' finished OK in {elapsed:.1f}s.", flush=True)
                    else:
                        print(f"[Parallel] Track '{tid}' FAILED (exit={ret}) after {elapsed:.1f}s!", flush=True)
                        failures.append(tid)
            running = still_running
            active_counter[0] = len(running)
            if running:
                time.sleep(0.5)
    finally:
        stop_evt.set()
        if mon_th is not None:
            mon_th.join(timeout=2.0)

    if failures:
        raise RuntimeError(f"Parallel Colab GPU training failed for tracks: {failures}")
    return 0


def _cuda_device_arg(val: str) -> str:
    s = str(val or "").strip().lower()
    if s == "cuda" or (s.startswith("cuda:") and s[5:].isdigit()):
        return s
    raise argparse.ArgumentTypeError(
        f"仅允许 CUDA GPU 设备（'cuda' 或 'cuda:<idx>'），已移除 CPU/auto 回退；收到 '{val}'。"
    )


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(
        prog="newAlphaGPT",
        description="统一平台命令行：数据冻结 / Colab GPU 专属并行训练 / Colab同步 / 模拟盘 / 推送 / 大屏（已禁用本地 CPU 训练）",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-tracks", help="列出所有已注册独立专线")

    p_freeze = sub.add_parser("freeze-data", help="拉取并交叉核验真实行情，冻结为离线快照")
    p_freeze.add_argument("--track", type=str, default="", help="指定专线 ID")
    p_freeze.add_argument("--all", action="store_true", help="冻结全部专线")
    p_freeze.add_argument("--source", type=str, default="", help="覆盖数据源（tencent_em/akshare/baostock/csv/tushare/http_api/mcp）")

    p_train = sub.add_parser("train", help="仅限 Google Colab CUDA GPU 并行训练专线并产出 6 件套档案袋（拒绝 CPU）")
    p_train.add_argument("--track", type=str, default="")
    p_train.add_argument("--all", action="store_true", help="并行训练全部 9 条专线")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--seeds", type=int, default=3, help="融合多策略种子数量（默认3）")
    p_train.add_argument("--steps", type=int, default=0, help="覆盖训练步数（0=用专线默认值）")
    p_train.add_argument("--device", type=_cuda_device_arg, default="cuda", help="仅允许 cuda / cuda:<idx>（已彻底禁用 CPU 训练）")
    p_train.add_argument("--parallel-tracks", type=int, default=0, help="并行专线数（0=按显存与内存自动拉满，L4/A100 可达 9 线同时跑）")
    p_train.add_argument("--gpu-monitor", action="store_true", help="每 10 秒打印 nvidia-smi GPU 利用率、显存与功耗")

    p_daily = sub.add_parser("run-daily", help="生成最新信号、更新统一模拟盘并生成/发送统一推送日报")
    p_daily.add_argument("--track", type=str, default="")
    p_daily.add_argument("--all", action="store_true")
    mode_grp = p_daily.add_mutually_exclusive_group()
    mode_grp.add_argument("--offline", action="store_true", help="纯离线使用本地快照（默认）")
    mode_grp.add_argument("--online", action="store_true", help="拉取最新在线增量并做30天重叠核验")
    p_daily.add_argument("--push", action="store_true", help="实际发送给 .env 中已配置的外部推送渠道")

    p_dash = sub.add_parser("dashboard", help="启动统一多专线本地 Streamlit 监控大屏")
    p_dash.add_argument("--port", type=int, default=8501)

    p_pack = sub.add_parser("pack-colab", help="将全部代码与 9 份已核验离线快照打包成 Colab 轻量压缩包")
    p_pack.add_argument("--out", type=str, default="", help="自定义输出 zip 路径")

    p_pack_res = sub.add_parser("pack-results", help="在 Colab 端将训练产物打包成结果 zip 便于回传本地")
    p_pack_res.add_argument("--out", type=str, default="", help="自定义输出 zip 路径")

    p_imp = sub.add_parser("import-colab", help="导入 Colab GPU 训练完成的结果 zip 并刷新本地模拟盘与日报")
    p_imp.add_argument("results_zip", type=str, help="Colab 产出的 outputs_colab_results.zip 路径")
    p_imp.add_argument("--no-refresh", action="store_true", help="仅导入模型与报告，不自动刷新模拟盘日报")

    args = parser.parse_args()
    tracks = discover_tracks()

    if args.cmd == "list-tracks":
        for tid, e in tracks.items():
            print(f"- {tid}: {e.track_name} ({e.config_path})")

    elif args.cmd == "freeze-data":
        targets = list(tracks.keys()) if args.all or not args.track else [args.track]
        for tid in targets:
            mod = tracks[tid].module("data_fetcher")
            manifest = mod.freeze_snapshot(source_override=args.source or None)
            print(f"[Snapshot] {tid} | integrity_passed={manifest['integrity_passed']} | symbols={manifest['symbol_count']} | sha256={manifest['combined_sha256'][:16]}...")

    elif args.cmd == "train":
        # Hard guard BEFORE spawning any child process or loading data
        dev = require_cuda_device(args.device)
        if args.all or not args.track:
            targets = list(tracks.keys())
        else:
            targets = [t.strip() for t in args.track.split(",") if t.strip()]

        profile = get_gpu_runtime_profile(dev)
        max_parallel = int(profile["recommended_parallel_tracks"]) if args.parallel_tracks <= 0 else int(args.parallel_tracks)
        if max_parallel > 1 and len(targets) > 1:
            print(
                f"[Colab GPU Profile] {profile['device']} | RAM={profile['host_ram_gb']}GB | "
                f"bf16={profile['use_bf16']} | parallel_tracks={min(max_parallel, len(targets))}/{len(targets)}",
                flush=True,
            )
            _run_tracks_parallel(targets, args.seed, args.seeds, args.steps, args.device, max_parallel, gpu_monitor=args.gpu_monitor)
            return

        stop_evt = threading.Event()
        active_counter = [1]
        mon_th = _start_gpu_monitor(stop_evt, active_counter, len(targets)) if args.gpu_monitor else None
        try:
            for tid in _sort_targets_longest_first(targets):
                mod = tracks[tid].module("train")
                res = mod.run_training(
                    seed=args.seed,
                    steps_override=(args.steps if args.steps > 0 else None),
                    n_seeds=args.seeds,
                    device=args.device,
                )
                print(json.dumps({
                    "track": tid,
                    "run_id": res["run_meta"]["run_id"],
                    "run_dir": res["run_dir"],
                    "device_used": res["run_meta"].get("device_used", ""),
                    "winning_arch": res["run_meta"]["winning_arch"],
                    "ensemble_size": len(res["ensemble_formulas"]),
                    "deployment_gate": (res.get("audit_checks") or {}).get("deployment_gate", {}).get("label", ""),
                    "test_metrics": res["metrics_by_split"]["test"][0] if res["metrics_by_split"].get("test") else {},
                }, ensure_ascii=False, indent=2), flush=True)
        finally:
            stop_evt.set()
            if mon_th is not None:
                mon_th.join(timeout=2.0)

    elif args.cmd == "run-daily":
        targets = list(tracks.keys()) if args.all or not args.track else [args.track]
        offline_mode = not args.online
        out = run_daily_cycle(track_ids=targets, offline_only=offline_mode, send_notifications=args.push)
        print(json.dumps({"offline_only": offline_mode, "notify_title": out["notify_title"], "notify_results": out["notify_results"]}, ensure_ascii=False, indent=2))

    elif args.cmd == "dashboard":
        app_path = PROJECT_ROOT / "core_platform" / "dashboard" / "app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)], check=False)

    elif args.cmd == "pack-colab":
        info = pack_colab_bundle(args.out or None)
        print(json.dumps(info, ensure_ascii=False, indent=2))

    elif args.cmd == "pack-results":
        info = pack_colab_results(args.out or None)
        print(json.dumps(info, ensure_ascii=False, indent=2))

    elif args.cmd == "import-colab":
        info = import_colab_results(args.results_zip, refresh_daily=not args.no_refresh)
        print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
