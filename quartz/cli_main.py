#!/usr/bin/env python3
"""CLI parser helpers for QUARTZ training entrypoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path


def build_arg_parser(game_names):
    parser = argparse.ArgumentParser(description="QUARTZ AlphaZero Training")
    parser.add_argument("--game", choices=list(game_names), default="gomoku15")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument(
        "--arena",
        nargs=2,
        metavar=("MODEL_A", "MODEL_B"),
        help="Compare two models head-to-head (e.g. --arena best_a.pt best_b.pt)",
    )
    parser.add_argument("--arena-games", type=int, default=50)
    parser.add_argument(
        "--arena-3agent",
        nargs=2,
        metavar=("CURRENT", "BEST"),
        help="3-agent arena: current model, best model, + random anchor",
    )
    parser.add_argument(
        "--concurrent",
        action="store_true",
        default=True,
        help="Run self-play in background thread while training (default: on)",
    )
    parser.add_argument(
        "--no-pipeline",
        dest="concurrent",
        action="store_false",
        help="Disable pipelined self-play (sequential mode for debugging)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "jax", "torch"],
        default="auto",
        help="ML backend: auto (prefer torch), jax (explicit opt-in), torch",
    )
    parser.add_argument(
        "--no-autotune",
        dest="autotune",
        action="store_false",
        help="Disable hardware-based runtime autotuning",
    )
    parser.add_argument(
        "--retune",
        action="store_true",
        help="Ignore saved autotune profile and rerun warmup benchmark",
    )
    parser.add_argument(
        "--rust-nn", action="store_true", default=True, help=argparse.SUPPRESS
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--replay-buffer",
        type=int,
        default=None,
        help="Replay buffer capacity override",
    )
    parser.add_argument(
        "--replay-recent-frac",
        type=float,
        default=None,
        help="Fraction of each training batch drawn from recent replay",
    )
    parser.add_argument(
        "--replay-window",
        type=int,
        default=None,
        help="Recent replay sampling window size",
    )
    parser.add_argument(
        "--go-ruleset",
        choices=["chinese", "japanese", "korean"],
        default=None,
        help="Override Go ruleset preset",
    )
    parser.add_argument(
        "--go-scoring",
        choices=["area", "territory"],
        default=None,
        help="Override Go scoring mode",
    )
    parser.add_argument("--go-komi", type=float, default=None, help="Override Go komi")
    parser.add_argument(
        "--go-allow-suicide", action="store_true", help="Allow suicide moves in Go"
    )
    parser.add_argument(
        "--chess960-index",
        type=int,
        default=None,
        help="Use a fixed Chess960 Scharnagl index (0-959)",
    )
    parser.add_argument(
        "--patience", type=int, default=15, help="Early stopping patience"
    )
    parser.add_argument(
        "--inner-patience",
        type=int,
        default=8,
        help="Loose within-iteration early stopping patience (0 disables)",
    )
    parser.add_argument(
        "--inner-min-fraction",
        type=float,
        default=0.7,
        help="Minimum fraction of planned train steps to run before inner stopping can trigger",
    )
    parser.add_argument(
        "--inner-min-delta",
        type=float,
        default=5e-4,
        help="Minimum inner-step loss improvement to reset plateau tracking",
    )
    parser.add_argument(
        "--inner-ema-alpha",
        type=float,
        default=0.2,
        help="EMA smoothing for inner-step plateau tracking",
    )
    parser.add_argument("--rust-binary", default="./target/release/mcts_demo")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=5,
        help="Run Glicko-2 evaluation every N iterations",
    )
    parser.add_argument(
        "--eval-games", type=int, default=200, help="Number of games per evaluation"
    )
    parser.add_argument(
        "--selfplay-parallel",
        type=int,
        default=None,
        help="Override foreground self-play process parallelism",
    )
    parser.add_argument(
        "--bg-parallel",
        type=int,
        default=None,
        help="Override background self-play process parallelism",
    )
    parser.add_argument(
        "--bg-batch-games",
        type=int,
        default=None,
        help="Override background self-play games per refill cycle",
    )
    parser.add_argument(
        "--mcts-threads",
        type=int,
        default=None,
        help="Override Rust MCTS threads per self-play search",
    )
    parser.add_argument(
        "--nn-batch-size",
        type=int,
        default=None,
        help="Override Rust->Python NN batch size",
    )
    parser.add_argument(
        "--search-profile",
        choices=["quartz", "baseline", "baseline_strict"],
        default=None,
        help="Rust MCTS profile: quartz, baseline shared substrate, or baseline_strict",
    )
    parser.add_argument(
        "--vl-mode",
        choices=["disabled", "fixed", "adaptive", "vvisit_only", "vvalue_only"],
        default=None,
        help="Virtual loss mode override for ablation study",
    )
    parser.add_argument(
        "--games", type=int, default=None, help="Self-play games per iteration override"
    )
    parser.add_argument(
        "--resident-session",
        action="store_true",
        help="Experimental: enable Rust resident search sessions for self-play",
    )
    parser.add_argument(
        "--runtime-autotune",
        action="store_true",
        help="Enable experimental online runtime retuning during training",
    )
    parser.add_argument(
        "--no-eval-selfplay-isolation",
        dest="eval_selfplay_isolation",
        action="store_false",
        help="Allow background self-play to continue during evaluation",
    )
    parser.add_argument(
        "--fair-opening",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable balanced fair opening generator for non-Renju Gomoku modes (disallowed on gomoku15_renju)",
    )
    parser.add_argument(
        "--fair-opening-style",
        choices=["local_box_balanced", "pro", "long_pro"],
        default=None,
        help="Fair opening generation style for non-Renju Gomoku modes",
    )
    parser.add_argument(
        "--fair-opening-min-plies",
        type=int,
        default=None,
        help="Minimum number of pre-placed opening stones when fair opening is enabled",
    )
    parser.add_argument(
        "--fair-opening-max-plies",
        type=int,
        default=None,
        help="Maximum number of pre-placed opening stones when fair opening is enabled",
    )
    parser.add_argument(
        "--fair-opening-balance-window",
        type=float,
        default=None,
        help="Maximum |V(s)| balance window in [-1, 1] for generated fair openings",
    )
    parser.add_argument(
        "--fair-opening-book",
        default=None,
        help="Optional JSON or coordinate-text opening book file path",
    )
    parser.add_argument(
        "--fair-opening-book-size",
        type=int,
        default=None,
        help="Number of D4-unique balanced openings to generate for evaluation",
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Initial model weights checkpoint loaded before iter 0 (for matched-init fair ablations)",
    )
    parser.add_argument(
        "--fair-ablation",
        action="store_true",
        help="Lock synchronous inline self-play, fixed SGD steps, zero autotune/early-stop drift, and deterministic seeds",
    )
    parser.add_argument(
        "--symmetry-augment",
        action="store_true",
        help="Enable D4 dihedral symmetry augmentation during replay sampling for equivariant square boards",
    )
    parser.set_defaults(eval_selfplay_isolation=True)
    return parser


@dataclass(frozen=True)
class CliPrepareHooks:
    torch: object
    np: object
    random_mod: object
    game_configs: dict
    get_encoder: object
    apply_config_overrides: object
    is_go_game: object
    default_output_dir: object
    resolve_runtime_paths: object
    auto_device_name: object
    detect_hardware_spec: object
    configure_torch_rocm_runtime: object
    supports_rust_eval_state_machine: object
    supports_rust_selfplay_state_machine: object
    autotune_training_cfg: object
    clamp_runtime_cfg_to_hardware: object
    max_supported_threads: object
    gpu_host_thread_cap: object
    gpu_interop_thread_cap: object
    alphazero_net_cls: type
    load_torch_state_dict_checked: object
    get_actor_model: object
    load_autotune_profile: object
    apply_runtime_overrides: object
    run_autotune_benchmark: object
    save_autotune_profile: object
    probe_inference_batch_size: object
    clamp_thread_count: object


@dataclass(frozen=True)
class PreparedTrainingContext:
    cfg: dict
    base_cfg: dict
    base_dir: str
    device: object
    hw: object
    model: object
    backend: object
    optimizer: object
    actor_source: object
    benchmark_info: object
    model_path: str
    latest_model_path: str
    best_model_path: str
    replay_path: str
    log_path: str
    autotune_profile_path: str
    n_params: int


@dataclass(frozen=True)
class MainRuntimeHooks:
    torch: object
    np: object
    game_configs: dict
    serve: object
    arena_3agent: object
    arena_rust_nn: object
    arena_compare: object
    print_autotune_summary: object
    is_go_game: object
    replay_buffer_cls: type
    early_stopping_cls: type
    early_stopping_enabled: object
    load_eval_autotune_profile: object
    has_eval_system: bool
    recommend_eval_parallel_workers: object
    max_supported_threads: object
    eval_config_cls: type
    training_evaluator_cls: type
    build_training_game_adapter: object
    ensure_best_checkpoint_compatible: object
    selfplay_worker_cls: type
    initial_replay_fill_target: object
    online_autotune_controller_cls: type
    clear_nn_eval_cache: object
    round_or_none: object
    wait_for_worker_progress: object
    selfplay_rust_nn_batched: object
    compute_train_steps: object
    train_epoch: object
    replay_metrics: object
    rust_nn_evaluator_engine_cls: type
    clone_actor_model: object
    load_actor_source_from_checkpoint: object
    tree_mcts_engine_cls: type
    benchmark_eval_parallel_workers: object
    make_json_safe: object
    generate_training_plots: object


def _checkpoint_cfg_payload(cfg: dict) -> dict:
    return {
        key: value
        for key, value in cfg.items()
        if not str(key).startswith("_") and not callable(value)
    }


def _save_model_checkpoint(backend, model, torch_mod, path: str, cfg: dict) -> None:
    if backend:
        backend.save(path, cfg=cfg)
        return
    torch_mod.save(
        {"model_state_dict": model.state_dict(), "cfg": _checkpoint_cfg_payload(cfg)},
        path,
    )


def _sha256_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _write_checkpoint_status(
    base_dir: str,
    latest_model_path: str,
    best_model_path: str,
    *,
    best_checkpoint_bootstrap: bool,
    saw_promotion: bool,
) -> dict:
    latest_exists = os.path.exists(latest_model_path)
    best_exists = os.path.exists(best_model_path)
    preferred_name = None
    # P1 (audit_codex_20260425.md W4): the preferred-checkpoint signal
    # gates which file `ablation_study.resolve_model_path` returns. The
    # prior logic keyed on `best_checkpoint_bootstrap` (a per-run flag
    # set only when *this* run seeded best.pt with the untrained model),
    # which leaked across re-runs: a fresh run that reused an output
    # directory with a prior-run bootstrap best.pt would set
    # `best_checkpoint_bootstrap=False` (because best.pt already
    # existed), and the status would advertise the still-untrained best
    # as preferred. Keying on `saw_promotion` instead means we only
    # prefer best.pt after a real promotion event in this run; otherwise
    # we point at this run's latest.pt, which always reflects the most
    # recently trained weights.
    if best_exists and saw_promotion:
        preferred_name = Path(best_model_path).name
    elif latest_exists:
        preferred_name = Path(latest_model_path).name
    elif best_exists:
        preferred_name = Path(best_model_path).name
    payload = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_model_path": str(latest_model_path),
        "best_model_path": str(best_model_path),
        "latest_exists": bool(latest_exists),
        "best_exists": bool(best_exists),
        "best_checkpoint_bootstrap_seeded": bool(best_checkpoint_bootstrap),
        "saw_promotion": bool(saw_promotion),
        "preferred_posttrain_checkpoint": preferred_name,
    }
    status_path = Path(base_dir) / "checkpoint_status.json"
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _replay_fill_worker_error(
    bg_status, stall_timeout_s, replay_size, no_progress_age_s, repeated_error_limit=3
):
    if not bg_status.get("alive", True):
        return (
            "background self-play worker exited during replay fill: "
            f"{bg_status.get('last_error') or 'thread exited'}"
        )
    consecutive_errors = int(bg_status.get("consecutive_errors", 0) or 0)
    if consecutive_errors <= 0:
        return None
    last_error = bg_status.get("last_error") or "no progress"
    if replay_size <= 0 and consecutive_errors >= repeated_error_limit:
        return f"background self-play worker failed to seed replay: {last_error}"
    if (
        no_progress_age_s > min(10.0, stall_timeout_s / 3.0)
        and consecutive_errors >= repeated_error_limit
    ):
        return f"background self-play worker made no replay-fill progress: {last_error}"
    if bg_status.get("last_progress_age_s", 0.0) > stall_timeout_s:
        return f"background self-play worker stalled during replay fill: {last_error}"
    return None


def _apply_safe_runtime_env_overrides(cfg):
    if not os.environ.get("QUARTZ_SAFE_RUNTIME"):
        return dict(cfg)
    safe_cfg = dict(cfg)
    safe_cfg["_disable_resident_session"] = True
    bootstrap_cap = int(os.environ.get("QUARTZ_SAFE_BOOTSTRAP_TARGET_CAP", "16") or 16)
    parallel_cap = int(os.environ.get("QUARTZ_SAFE_SELFPLAY_PARALLEL_CAP", "4") or 4)
    batch_games_cap = int(
        os.environ.get("QUARTZ_SAFE_SELFPLAY_BATCH_GAMES_CAP", "4") or 4
    )
    safe_cfg["_bootstrap_replay_target_cap"] = max(1, bootstrap_cap)
    safe_cfg["_selfplay_parallel_cap"] = max(1, parallel_cap)
    safe_cfg["_selfplay_batch_games_cap"] = max(1, batch_games_cap)
    return safe_cfg


def prepare_training_context(args, runtime_hooks: CliPrepareHooks):
    torch = runtime_hooks.torch
    np = runtime_hooks.np
    random_mod = runtime_hooks.random_mod
    requested_backend = str(args.backend or "auto").lower()
    jax_requested = (
        requested_backend == "jax" or str(args.device or "").lower() == "jax"
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random_mod.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = dict(runtime_hooks.game_configs[args.game])
    cfg["_name"] = args.game
    cfg["seed"] = int(args.seed)
    cfg["_resident_session"] = bool(args.resident_session)

    fair_ablation_flag = bool(getattr(args, "fair_ablation", False))
    if fair_ablation_flag:
        args.concurrent = False
        args.autotune = False
        args.runtime_autotune = False
        args.patience = 0
        args.inner_patience = 0
        cfg["fair_ablation"] = True

    if getattr(args, "symmetry_augment", False):
        if args.game not in {"chess", "chess960"}:
            cfg["symmetry_augment"] = True

    if runtime_hooks.get_encoder is not None:
        try:
            cfg["_encoder"] = runtime_hooks.get_encoder(args.game)
            print(
                f"  Encoder: {type(cfg['_encoder']).__name__} "
                f"({cfg['_encoder'].n_channels}ch, {cfg['_encoder'].n_actions} actions)"
            )
        except KeyError:
            cfg["_encoder"] = None
    else:
        cfg["_encoder"] = None

    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            overrides = json.load(f)
            cfg = runtime_hooks.apply_config_overrides(cfg, overrides)

    if args.replay_buffer is not None:
        cfg["buf"] = max(1, int(args.replay_buffer))
    if args.replay_recent_frac is not None:
        cfg["recent_frac"] = float(max(0.0, min(1.0, args.replay_recent_frac)))
    if args.replay_window is not None:
        cfg["recent_window"] = max(0, int(args.replay_window))
    if runtime_hooks.is_go_game(args.game):
        if args.go_ruleset is not None:
            cfg["go_ruleset"] = args.go_ruleset
        if args.go_scoring is not None:
            cfg["go_scoring"] = args.go_scoring
        if args.go_komi is not None:
            cfg["go_komi"] = float(args.go_komi)
        if args.go_allow_suicide:
            cfg["go_allow_suicide"] = True
    if cfg.get("chess960", False) and args.chess960_index is not None:
        cfg["chess960_index"] = max(0, min(959, int(args.chess960_index)))
    if args.search_profile is not None:
        cfg["search_profile"] = args.search_profile
    if args.vl_mode is not None:
        cfg["vl_mode"] = args.vl_mode
    if args.games is not None:
        cfg["games"] = max(1, int(args.games))

    fair_opening_arg = getattr(args, "fair_opening", None)
    if fair_opening_arg is not None:
        cfg["fair_opening"] = bool(fair_opening_arg)
    if getattr(args, "fair_opening_style", None) is not None:
        cfg["fair_opening_style"] = str(args.fair_opening_style)
    if getattr(args, "fair_opening_min_plies", None) is not None:
        cfg["fair_opening_min_plies"] = max(1, int(args.fair_opening_min_plies))
    if getattr(args, "fair_opening_max_plies", None) is not None:
        cfg["fair_opening_max_plies"] = max(1, int(args.fair_opening_max_plies))
    if getattr(args, "fair_opening_balance_window", None) is not None:
        cfg["fair_opening_balance_window"] = float(args.fair_opening_balance_window)
    if getattr(args, "fair_opening_book", None) is not None:
        cfg["fair_opening_book"] = str(args.fair_opening_book)
    if getattr(args, "fair_opening_book_size", None) is not None:
        cfg["fair_opening_book_size"] = max(1, int(args.fair_opening_book_size))
    if cfg.get("fair_opening"):
        from quartz.fair_openings import validate_fair_opening_option

        validate_fair_opening_option(args.game, True)

    base_dir = args.output or runtime_hooks.default_output_dir(args.game)
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    paths = runtime_hooks.resolve_runtime_paths(
        base_dir, explicit_model=args.model, resume=args.resume
    )
    model_path = paths["load_model_path"]
    latest_model_path = paths["latest_model_path"]
    best_model_path = paths["best_model_path"]
    replay_path = paths["replay_path"]
    log_path = paths["log_path"]
    autotune_profile_path = paths["autotune_profile_path"]

    device = (
        "jax"
        if jax_requested
        else (
            torch.device(runtime_hooks.auto_device_name())
            if args.device == "auto"
            else torch.device(args.device)
        )
    )
    hw = runtime_hooks.detect_hardware_spec(device)
    if not jax_requested:
        runtime_hooks.configure_torch_rocm_runtime(hw)
    base_cfg = dict(cfg)
    eval_runner_mode = "python_batched"
    if os.path.exists(args.rust_binary):
        eval_runner_mode = (
            "rust_eval_state_machine"
            if runtime_hooks.supports_rust_eval_state_machine(cfg.get("_name"))
            else "shared_client_session"
        )
    selfplay_runner_mode = (
        "rust_selfplay_state_machine"
        if os.path.exists(args.rust_binary)
        and runtime_hooks.supports_rust_selfplay_state_machine(cfg.get("_name"))
        else "python_batched"
    )
    cfg["_selfplay_topology_version"] = 6
    cfg["_shared_eval_session"] = True
    cfg["_broker_enabled"] = False
    cfg["_eval_runner_mode"] = eval_runner_mode
    cfg["_selfplay_runner_mode"] = selfplay_runner_mode
    cfg["_runtime_tuner_enabled"] = bool(args.runtime_autotune)
    cfg["_eval_selfplay_isolated"] = bool(args.eval_selfplay_isolation)
    if args.autotune:
        cfg = runtime_hooks.autotune_training_cfg(cfg, hw, concurrent=args.concurrent)
        cfg["_resident_session"] = bool(args.resident_session)
    cfg["_selfplay_topology_version"] = 6
    cfg["_shared_eval_session"] = True
    cfg["_broker_enabled"] = False
    cfg["_eval_runner_mode"] = eval_runner_mode
    cfg["_selfplay_runner_mode"] = selfplay_runner_mode
    cfg = _apply_safe_runtime_env_overrides(cfg)
    cfg = runtime_hooks.clamp_runtime_cfg_to_hardware(cfg, hw)
    if not jax_requested:
        try:
            if getattr(device, "type", str(device)) == "cpu":
                torch.set_num_threads(runtime_hooks.max_supported_threads(hw))
            else:
                torch.set_num_threads(runtime_hooks.gpu_host_thread_cap(hw))
        except Exception:
            pass
        try:
            if getattr(device, "type", str(device)) == "cpu":
                torch.set_num_interop_threads(
                    max(
                        1,
                        min(
                            runtime_hooks.max_supported_threads(hw),
                            getattr(hw, "physical_cpus", 1) or 1,
                        ),
                    )
                )
            else:
                torch.set_num_interop_threads(runtime_hooks.gpu_interop_thread_cap(hw))
        except Exception:
            pass

    backend = None
    model = None
    n_params = 0
    optimizer = None

    if not args.arena:
        try:
            from quartz.backend import create_backend

            backend_device = "jax" if jax_requested else args.device
            backend = create_backend(
                cfg, device=backend_device, preference=args.backend
            )
            if os.path.exists(model_path):
                backend.load(model_path)
            elif (
                not args.resume
                and getattr(args, "init_checkpoint", None)
                and os.path.exists(str(args.init_checkpoint))
            ):
                backend.load(str(args.init_checkpoint))
                cfg["_init_checkpoint_path"] = str(args.init_checkpoint)
                cfg["_init_checkpoint_sha256"] = _sha256_file(str(args.init_checkpoint))
                print(
                    f"  Loaded matched init checkpoint: {args.init_checkpoint} "
                    f"(sha256={cfg['_init_checkpoint_sha256'][:16]})"
                )
            model = backend.get_torch_model()
            optimizer = getattr(backend, "optimizer", None)
            n_params = int(getattr(backend, "num_params", 0) or 0)
            print(f"  Using {backend.name.upper()} backend ({n_params:,} params)")
        except Exception as e:
            if jax_requested:
                print(
                    "  JAX backend requested explicitly, but initialization failed.\n"
                    "  On AMD Radeon Linux, current official JAX support is inference-only,\n"
                    "  so QUARTZ training with --backend jax is experimental.\n"
                    "  Use --backend torch for reliable local training."
                )
                raise
            print(f"  Backend init failed ({e}), using direct PyTorch")
            backend = None

    if backend is None:
        model = runtime_hooks.alphazero_net_cls(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if os.path.exists(model_path):
            try:
                runtime_hooks.load_torch_state_dict_checked(
                    model, model_path, torch, map_location=device
                )
                print(f"Loaded model: {model_path}")
            except Exception as exc:
                explicit_model = bool(args.model)
                if explicit_model:
                    raise
                print(f"  [WARN] Ignoring incompatible checkpoint {model_path} ({exc})")
        elif (
            not args.resume
            and getattr(args, "init_checkpoint", None)
            and os.path.exists(str(args.init_checkpoint))
        ):
            runtime_hooks.load_torch_state_dict_checked(
                model, str(args.init_checkpoint), torch, map_location=device
            )
            cfg["_init_checkpoint_path"] = str(args.init_checkpoint)
            cfg["_init_checkpoint_sha256"] = _sha256_file(str(args.init_checkpoint))
            print(
                f"  Loaded matched init checkpoint: {args.init_checkpoint} "
                f"(sha256={cfg['_init_checkpoint_sha256'][:16]})"
            )
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4
        )
    actor_source = runtime_hooks.get_actor_model(model, backend)
    cfg["_backend_name"] = backend.name if backend is not None else "torch"

    benchmark_info = None
    if args.autotune and not args.serve and not args.arena and not args.arena_3agent:
        profile = (
            None
            if args.retune
            else runtime_hooks.load_autotune_profile(autotune_profile_path, hw, cfg)
        )
        if profile is not None:
            cfg = runtime_hooks.apply_runtime_overrides(
                cfg, profile.get("overrides", {})
            )
            cfg = runtime_hooks.clamp_runtime_cfg_to_hardware(cfg, hw)
            benchmark_info = profile.get("benchmarks", {})
            print("  Auto-tune profile: loaded cached benchmark")
        else:
            print("  Auto-tune profile: running warmup benchmark...")
            overrides, benchmark_info = runtime_hooks.run_autotune_benchmark(
                cfg,
                backend,
                actor_source,
                optimizer,
                device,
                hw,
                args.rust_binary,
                concurrent=args.concurrent,
            )
            if overrides:
                cfg = runtime_hooks.apply_runtime_overrides(cfg, overrides)
                cfg = runtime_hooks.clamp_runtime_cfg_to_hardware(cfg, hw)
                runtime_hooks.save_autotune_profile(
                    autotune_profile_path, hw, cfg, overrides, benchmark_info
                )
                print(f"  Auto-tune profile: saved to {autotune_profile_path}")
            else:
                print("  Auto-tune profile: benchmark produced no overrides")

    if args.autotune and not args.serve and not args.arena:
        eval_batch_cap = cfg.get("_eval_batch_cap", 192)
        if eval_batch_cap < 32:
            eval_batch_cap = 32
        probe_model = actor_source if not isinstance(actor_source, dict) else None
        if probe_model is not None and not os.environ.get("QUARTZ_DISABLE_BATCH_PROBE"):
            try:
                probed_bs = runtime_hooks.probe_inference_batch_size(
                    probe_model, device, cfg, eval_batch_cap
                )
                if probed_bs > cfg.get("batch_size", 8):
                    cfg["batch_size"] = probed_bs
                    print(
                        f"  Batch size probe: optimal BS={probed_bs} (cap={eval_batch_cap})"
                    )
            except Exception as e:
                print(f"  Batch size probe: skipped ({e})")

    manual_runtime_overrides = {}
    if args.selfplay_parallel is not None:
        manual_runtime_overrides["selfplay_parallel"] = max(
            1, int(args.selfplay_parallel)
        )
    if args.bg_parallel is not None:
        manual_runtime_overrides["bg_parallel"] = max(1, int(args.bg_parallel))
    if args.bg_batch_games is not None:
        manual_runtime_overrides["bg_batch_games"] = max(1, int(args.bg_batch_games))
    if args.mcts_threads is not None:
        manual_runtime_overrides["n_threads"] = runtime_hooks.clamp_thread_count(
            args.mcts_threads, hw
        )
    if args.nn_batch_size is not None:
        manual_runtime_overrides["batch_size"] = max(1, int(args.nn_batch_size))
    if manual_runtime_overrides:
        cfg = runtime_hooks.apply_runtime_overrides(cfg, manual_runtime_overrides)
        cfg = runtime_hooks.clamp_runtime_cfg_to_hardware(cfg, hw)

    return PreparedTrainingContext(
        cfg=cfg,
        base_cfg=base_cfg,
        base_dir=base_dir,
        device=device,
        hw=hw,
        model=model,
        backend=backend,
        optimizer=optimizer,
        actor_source=actor_source,
        benchmark_info=benchmark_info,
        model_path=model_path,
        latest_model_path=latest_model_path,
        best_model_path=best_model_path,
        replay_path=replay_path,
        log_path=log_path,
        autotune_profile_path=autotune_profile_path,
        n_params=n_params,
    )


def run_training_main(
    args, ctx: PreparedTrainingContext, runtime_hooks: MainRuntimeHooks
):
    cfg = ctx.cfg
    base_cfg = ctx.base_cfg
    base_dir = ctx.base_dir
    device = ctx.device
    hw = ctx.hw
    model = ctx.model
    backend = ctx.backend
    optimizer = ctx.optimizer
    actor_source = ctx.actor_source
    latest_model_path = ctx.latest_model_path
    best_model_path = ctx.best_model_path
    replay_path = ctx.replay_path
    log_path = ctx.log_path
    n_params = ctx.n_params
    torch = runtime_hooks.torch

    if args.serve:
        serve_model = model if model is not None else actor_source
        runtime_hooks.serve(serve_model, cfg, device)
        return

    if cfg.get("foundry_mode") is not None and args.concurrent:
        raise RuntimeError(
            "Foundry training treatment requires --no-pipeline so evaluator "
            "generation identities remain atomic at iteration boundaries"
        )

    if args.arena_3agent:
        rating_path = os.path.join(base_dir, "glicko2_ratings.json")
        runtime_hooks.arena_3agent(
            args.arena_3agent[0],
            args.arena_3agent[1],
            cfg,
            device,
            games_per_pair=args.arena_games // 3,
            rust_binary=args.rust_binary,
            use_rust_nn=args.rust_nn,
            rating_path=rating_path,
        )
        return

    if args.arena:
        if args.rust_nn:
            print("  Arena mode: Rust MCTS + NN (full search stack)")
            wa, wb, d, wr, ci, sprt = runtime_hooks.arena_rust_nn(
                args.arena[0],
                args.arena[1],
                cfg,
                device,
                args.arena_games,
                args.rust_binary,
            )
        else:
            print("  Arena mode: Python TreeMCTS")
            wa, wb, d, wr, ci, sprt = runtime_hooks.arena_compare(
                args.arena[0], args.arena[1], cfg, device, args.arena_games
            )
        print(
            f"Arena: A={wa} B={wb} D={d} | WinRate_A={wr:.3f} 95%CI=[{ci[0]:.3f},{ci[1]:.3f}] SPRT={sprt}"
        )
        if sprt == "H1_accept":
            print("  → SPRT: Model A is significantly stronger (p<0.05)")
        elif sprt == "H0_accept":
            print("  → SPRT: No significant difference (p<0.05)")
        else:
            print(f"  → SPRT: Inconclusive after {args.arena_games} games")
        return

    print(f"Game: {args.game} ({cfg['board']}×{cfg['board']})")
    print(f"Model: {n_params:,} params, {cfg['filters']}f×{cfg['blocks']}b")
    print(f"Backend: {backend.name if backend else 'PyTorch (direct)'}")
    print(f"Device: {device}")
    print(f"Output: {base_dir}")
    if cfg.get("search_profile", "quartz") != "quartz":
        print(f"Search profile: {cfg.get('search_profile')}")
    if cfg.get("_resident_session", False):
        print("  Self-play transport: experimental resident Rust session ENABLED")
    runtime_hooks.print_autotune_summary(base_cfg, cfg, hw)
    print(
        f"Replay sampling: {int(cfg.get('recent_frac', 0.0) * 100)}% recent,"
        f" window={cfg.get('recent_window', 0):,}"
    )
    print(f"Replay buffer: capacity={cfg['buf']:,}, batch={cfg['batch']}")
    if runtime_hooks.is_go_game(args.game):
        print(
            "Go rules: "
            f"ruleset={cfg.get('go_ruleset', 'chinese')} "
            f"scoring={cfg.get('go_scoring', 'area')} "
            f"komi={cfg.get('go_komi', 7.5):.1f} "
            f"allow_suicide={bool(cfg.get('go_allow_suicide', False))}"
        )
    if cfg.get("chess960", False):
        start_desc = cfg.get("chess960_index")
        print(
            f"Chess960 start: {'randomized' if start_desc is None else f'index={start_desc}'}"
        )

    import inspect as _inspect

    replay_kwargs = {
        "recent_fraction": cfg.get("recent_frac", 0.0),
        "recent_window": cfg.get("recent_window", 0),
    }
    try:
        replay_sig = _inspect.signature(runtime_hooks.replay_buffer_cls)
        if "seed" in replay_sig.parameters:
            replay_kwargs["seed"] = int(args.seed)
        if "symmetry_augment" in replay_sig.parameters:
            replay_kwargs["symmetry_augment"] = bool(
                cfg.get("symmetry_augment", False)
                and args.game not in {"chess", "chess960"}
            )
        if "board_size" in replay_sig.parameters:
            replay_kwargs["board_size"] = int(cfg.get("board", 0) or 0) or None
        if "pass_action" in replay_sig.parameters:
            replay_kwargs["pass_action"] = (
                int(cfg["board"]) ** 2 if runtime_hooks.is_go_game(args.game) else None
            )
    except Exception:
        pass
    replay = runtime_hooks.replay_buffer_cls(cfg["buf"], **replay_kwargs)
    if args.resume:
        n = replay.load(replay_path)
        if n:
            print(f"Loaded {n} positions from replay")
    outer_stopper = (
        runtime_hooks.early_stopping_cls(
            patience=args.patience,
            warmup=20 if args.concurrent else 10,
            ema_alpha=0.25 if args.concurrent else 0.30,
        )
        if runtime_hooks.early_stopping_enabled(
            args.patience, concurrent=args.concurrent
        )
        else None
    )
    inner_stop_cfg = {
        "patience": max(0, int(args.inner_patience)),
        "min_fraction": float(max(0.0, min(1.0, args.inner_min_fraction))),
        "min_delta": float(max(0.0, args.inner_min_delta)),
        "ema_alpha": float(max(0.01, min(1.0, args.inner_ema_alpha))),
    }
    log_f = open(log_path, "a")
    if cfg.get("fair_ablation"):
        fair_manifest_row = runtime_hooks.make_json_safe(
            {
                "_type": "fair_ablation_manifest",
                "game": args.game,
                "seed": int(args.seed),
                "iterations": int(args.iterations),
                "planned_games_per_iter": int(cfg["games"]),
                "planned_steps_per_iter": int(cfg["steps"]),
                "batch": int(cfg["batch"]),
                "batch_size": int(cfg.get("batch_size", 8) or 8),
                "n_threads": cfg.get("n_threads"),
                "concurrent": bool(args.concurrent),
                "autotune": bool(args.autotune),
                "patience": int(args.patience),
                "inner_patience": int(args.inner_patience),
                "fair_opening": bool(cfg.get("fair_opening", False)),
                "fair_opening_style": cfg.get("fair_opening_style"),
                "symmetry_augment": bool(cfg.get("symmetry_augment", False)),
                "init_checkpoint_path": cfg.get("_init_checkpoint_path"),
                "init_checkpoint_sha256": cfg.get("_init_checkpoint_sha256"),
            }
        )
        log_f.write(json.dumps(fair_manifest_row) + "\n")
        log_f.flush()
        with open(os.path.join(base_dir, "fair_ablation_manifest.json"), "w") as _mf:
            json.dump(fair_manifest_row, _mf, indent=2)

    training_evaluator = None
    eval_autotune_profile_path = os.path.join(base_dir, "eval_autotune.json")
    cached_eval_parallel_workers = runtime_hooks.load_eval_autotune_profile(
        eval_autotune_profile_path, hw, cfg, args.eval_games
    )
    eval_workers_autotuned = cached_eval_parallel_workers is not None
    rust_ok = os.path.exists(args.rust_binary)
    best_checkpoint_bootstrap = False
    saw_promotion = False
    if runtime_hooks.has_eval_system:
        eval_parallel_workers = (
            cached_eval_parallel_workers
            or runtime_hooks.recommend_eval_parallel_workers(
                hw, cfg, args.eval_games, rust_ok=rust_ok
            )
        )
        eval_parallel_workers = max(
            1, min(int(eval_parallel_workers), runtime_hooks.max_supported_threads(hw))
        )
        eval_cfg = runtime_hooks.eval_config_cls(
            num_games=args.eval_games,
            promotion_threshold=0.55,
            confidence=0.95,
            sanity_check_interval=5,
            ladder_path=os.path.join(base_dir, "glicko2_ladder.json"),
            log_path=os.path.join(base_dir, "eval_matches.jsonl"),
            champion_path=os.path.join(base_dir, "champion.json"),
            seed=args.seed,
            parallel_workers=eval_parallel_workers,
        )
        game_factories = {
            game_name: (
                lambda game_name=game_name: runtime_hooks.build_training_game_adapter(
                    dict(cfg, _name=game_name)
                )
            )
            for game_name in runtime_hooks.game_configs
        }
        game_factory = game_factories.get(args.game)
        if game_factory:
            training_evaluator = runtime_hooks.training_evaluator_cls(config=eval_cfg)
            if not os.path.exists(best_model_path):
                best_checkpoint_bootstrap = True
                _save_model_checkpoint(backend, model, torch, best_model_path, cfg)
                _write_checkpoint_status(
                    base_dir,
                    latest_model_path,
                    best_model_path,
                    best_checkpoint_bootstrap=best_checkpoint_bootstrap,
                    saw_promotion=saw_promotion,
                )
            else:
                runtime_hooks.ensure_best_checkpoint_compatible(
                    best_model_path, backend, model, device
                )
            eval_worker_msg = str(eval_parallel_workers)
            if not eval_workers_autotuned:
                eval_worker_msg += " (first eval will benchmark)"
            print(
                f"  Eval system: Glicko-2 + PromotionGate "
                f"(every {args.eval_interval} iters, {args.eval_games} games, workers={eval_worker_msg})"
            )
        else:
            print(f"  Eval system: not available for {args.game}")

    if not rust_ok:
        print(f"WARNING: Rust binary not found at {args.rust_binary}")
        print("  Training requires Rust. Run: cargo build --release")
    cfg["_resident_session"] = bool(cfg.get("_resident_session", False))

    print(f"\n{'=' * 60}")
    print(f"  Training: {args.iterations} iterations, {cfg['games']} games/iter")
    if args.concurrent:
        print("  Mode: CONCURRENT (background self-play)")
    print(f"  Runtime tuner: {'enabled' if args.runtime_autotune else 'disabled'}")
    if args.concurrent:
        print(
            f"  Eval/self-play isolation: {'enabled' if args.eval_selfplay_isolation else 'disabled'}"
        )
    if outer_stopper is not None:
        print(
            f"  Outer early stopping: enabled (patience={args.patience}, warmup={outer_stopper.warmup})"
        )
    if inner_stop_cfg["patience"] > 0:
        print(
            "  Inner early stopping: "
            f"enabled (patience={inner_stop_cfg['patience']}, min_fraction={inner_stop_cfg['min_fraction']:.2f})"
        )
    print(f"{'=' * 60}\n")

    bg_worker = None
    if args.concurrent:
        if not rust_ok:
            print(
                "ERROR: --concurrent requires Rust binary. Run: cargo build --release"
            )
            sys.exit(1)
        bg_worker = runtime_hooks.selfplay_worker_cls(
            cfg, actor_source, device, replay, args.rust_binary
        )
        bg_worker.start()
        print("  [BG] Self-play worker started (Rust+NN)")
        last_replay_growth = len(replay)
        last_replay_growth_ts = time.time()
        while len(replay) < runtime_hooks.initial_replay_fill_target(
            cfg, bg_worker._recent_chunks
        ) and not (outer_stopper and outer_stopper.should_stop):
            time.sleep(0.5)
            bg_status = bg_worker.status()
            replay_size = len(replay)
            if replay_size > last_replay_growth:
                last_replay_growth = replay_size
                last_replay_growth_ts = time.time()
            worker_error = _replay_fill_worker_error(
                bg_status,
                bg_worker.REPLAY_STALL_TIMEOUT_S,
                replay_size=replay_size,
                no_progress_age_s=max(0.0, time.time() - last_replay_growth_ts),
            )
            if worker_error:
                raise RuntimeError(worker_error)
            status_suffix = ""
            if bg_status.get("consecutive_errors", 0) > 0:
                status_suffix = f" err={bg_status['consecutive_errors']}"
            fill_target = runtime_hooks.initial_replay_fill_target(
                cfg, bg_worker._recent_chunks
            )
            print(
                f"\r  [BG] Filling replay: {replay_size}/{fill_target}...{status_suffix}",
                end="",
                flush=True,
            )
        print()

    latest_eval = {
        "published_elo": None,
        "champion_elo": None,
        "elo_gap": None,
        "delta_elo": None,
        "score_rate": None,
        "eval_verdict": None,
    }
    from quartz import evaluator_runtime as _eval_runtime_mod
    from quartz import runtime_support as _runtime_support_mod

    train_search_manifest_hash = _runtime_support_mod.search_manifest_hash(cfg)
    online_tuner = (
        runtime_hooks.online_autotune_controller_cls(
            cfg, hw, enabled_iters=min(10, args.iterations), interval=2
        )
        if args.concurrent and args.runtime_autotune
        else None
    )

    # P04: concurrent-mode zero-SGD streak counter. Fires a WARN after
    # two consecutive iterations with `len(replay) >= cfg["batch"]` AND
    # `train_steps == 0` AND `args.concurrent` — the regime where the
    # bg_worker is producing samples but the learner is starved by
    # min_new=1 backpressure. Bootstrap iterations (replay < batch) do
    # not count toward the streak, since "no SGD this iter" is the
    # expected behavior there.
    zero_sgd_streak = 0
    foundry_checkpoint_identity_base = str(
        cfg.get("foundry_checkpoint_id") or ""
    ).strip()
    foundry_evaluator_identity_base = str(cfg.get("foundry_evaluator_id") or "").strip()
    for iteration in range(args.iterations):
        runtime_hooks.clear_nn_eval_cache()
        t0 = time.time()
        progress = iteration / max(args.iterations, 1)
        lr = 0.0002 + 0.5 * (0.02 - 0.0002) * (1 + math.cos(math.pi * progress))
        if optimizer:
            for pg in optimizer.param_groups:
                pg["lr"] = lr
        if backend:
            backend.set_lr(lr)
        avg_pflip = None
        should_early_stop = False
        entry = {
            "iter": iteration + 1,
            "search_manifest_hash": train_search_manifest_hash,
            "loss": None,
            "p_loss": None,
            "v_loss": None,
            "loss_ema": runtime_hooks.round_or_none(
                outer_stopper.loss_ema if outer_stopper else None
            ),
            "lr": round(lr, 6),
            "replay": len(replay),
            "new_pos": 0,
            "train_steps": 0,
            "planned_train_steps": 0,
            "time_s": None,
            "pos_per_s": None,
            "games_done": cfg["games"],
            "avg_pflip": None,
            "replay_freshness": None,
            # P03: exponential-decay freshness. The legacy `replay_freshness`
            # above (n_new / replay_size) is a turnover rate, not a
            # freshness — it can't distinguish a 5k buffer with 50 new
            # positions per iter from a 50k buffer with 500/iter. The new
            # field is monotone in mean sample age relative to a half-life
            # set by replay capacity. See ReplayMetrics.freshness_summary.
            "replay_freshness_summary": None,
            "policy_entropy": None,
            "value_std": None,
            "runtime_tune": None,
        }

        n_new = 0
        if args.concurrent:
            prev_bg = getattr(bg_worker, "_prev_count", 0)
            n_new, bg_now = runtime_hooks.wait_for_worker_progress(
                bg_worker, prev_bg, min_new=1, timeout_s=30.0
            )
            bg_worker._prev_count = bg_now
        elif rust_ok:
            # The executable Foundry adapter is currently admitted only by
            # the factorial harness's sequential (``--no-pipeline``) path.
            # Bind every root to the exact learner generation that supplied
            # its evaluator so STOP proposals cannot be reused after the
            # actor changes at the next iteration boundary.
            if cfg.get("foundry_mode") is not None:
                if not (
                    foundry_checkpoint_identity_base and foundry_evaluator_identity_base
                ):
                    raise RuntimeError(
                        "Foundry training requires non-empty checkpoint and "
                        "evaluator identity bases"
                    )
                generation = f"actor_gen_{iteration:06d}"
                cfg["foundry_checkpoint_id"] = (
                    f"{foundry_checkpoint_identity_base}:{generation}"
                )
                cfg["foundry_evaluator_id"] = (
                    f"{foundry_evaluator_identity_base}:{generation}"
                )
            selfplay_started_at = time.perf_counter()
            states, policies, outcomes, traces = runtime_hooks.selfplay_rust_nn_batched(
                cfg,
                actor_source,
                device,
                cfg["games"],
                args.rust_binary,
                parallel=cfg.get("selfplay_parallel", 4),
            )
            entry["selfplay_wallclock_s"] = round(
                time.perf_counter() - selfplay_started_at, 6
            )
            # Preserve campaign-wide search compute before replay-capacity
            # eviction can discard older samples.  These counters are summed
            # directly from the just-produced Rust metadata and therefore
            # describe every move generated in this iteration, not merely the
            # subset that remains in the final replay archive.
            trace_rows = [item for trace in traces for item in trace if item]
            entry["selfplay_nn_evals"] = sum(
                int((item.get("realized_budget") or {}).get("evaluator_calls") or 0)
                for item in trace_rows
            )
            entry["metacontroller_observations"] = sum(
                int(
                    (
                        (item.get("controller_summary") or {}).get("search_policy")
                        or {}
                    ).get("metacontroller_decisions")
                    or 0
                )
                for item in trace_rows
            )
            entry["metacontroller_actions"] = sum(
                int(
                    (
                        (item.get("controller_summary") or {}).get("search_policy")
                        or {}
                    ).get("metacontroller_actions")
                    or 0
                )
                for item in trace_rows
            )
            # In the inline path, the actor producing these games is the
            # learner's current actor at the start of this iteration. Use
            # `iteration` as the actor_generation tag so replay samples are
            # traceable to the learner step that produced them.
            for gs, gp, out, trace in zip(states, policies, outcomes, traces):
                replay.add_game(
                    gs,
                    gp,
                    out,
                    traces=trace,
                    actor_generation=int(iteration),
                )
                n_new += len(gs)
            all_pflips = [t.get("p_flip", 0) for tr in traces for t in tr if t]
            avg_pflip = sum(all_pflips) / max(len(all_pflips), 1) if all_pflips else 0
        else:
            print(
                "ERROR: Rust binary required for training. Run: cargo build --release"
            )
            print(f"  Expected: {args.rust_binary}")
            sys.exit(1)

        entry["replay_freshness"] = round(
            runtime_hooks.replay_metrics.freshness(n_new, len(replay)), 4
        )
        # P03: hoist current_actor_generation up here so it's defined
        # before the SGD-fired branch (where it was originally computed).
        # This lets freshness_summary fire on every iteration including
        # the bootstrap path where len(replay) < cfg["batch"] and the
        # SGD branch is skipped.
        current_actor_generation = int(
            getattr(bg_worker, "actor_generation", iteration)
            if bg_worker is not None
            else iteration
        )
        # P03: exponential-decay freshness aggregator. Uses the
        # `actor_generation` metadata stamped at add_game time + the
        # replay buffer's capacity to derive a half-life. Falls back
        # gracefully on test stubs that don't provide the helper.
        if hasattr(runtime_hooks.replay_metrics, "freshness_summary"):
            entry["replay_freshness_summary"] = (
                runtime_hooks.replay_metrics.freshness_summary(
                    replay, current_actor_generation
                )
            )

        if len(replay) >= cfg["batch"]:
            train_steps = runtime_hooks.compute_train_steps(
                cfg["steps"], cfg["batch"], n_new, concurrent=args.concurrent
            )
            # P04: concurrent-stall streak update.
            if train_steps <= 0 and args.concurrent:
                zero_sgd_streak += 1
                if zero_sgd_streak >= 2:
                    ratio = float(n_new) / max(1, cfg["batch"])
                    print(
                        f"[cli_main] WARN: 2 consecutive iterations with "
                        f"learner_steps==0. replay={len(replay)} "
                        f"cfg.batch={cfg['batch']} min_new_ratio={ratio:.3f} "
                        f"(n_new={n_new}). concurrent-mode backpressure is "
                        f"starving the learner. Lower the min_new threshold "
                        f"or raise selfplay parallelism.",
                        file=sys.stderr,
                        flush=True,
                    )
            elif train_steps > 0:
                zero_sgd_streak = 0
            if train_steps <= 0:
                elapsed = time.time() - t0
                entry.update(
                    {
                        # Always emit these three fields on every iteration so
                        # train_log.jsonl parses as a time series without special-
                        # casing replay-starved / waiting rows.
                        "loss": None,
                        "train_executed": False,
                        "train_steps": 0,
                        "planned_train_steps": train_steps,
                        "replay": len(replay),
                        "new_pos": n_new,
                        "time_s": round(elapsed, 1),
                        "pos_per_s": round(n_new / max(elapsed, 0.1), 1),
                        "replay_search_summary": runtime_hooks.replay_metrics.search_summary(
                            replay
                        ),
                    }
                )
                print(
                    f"[{iteration + 1:>3}/{args.iterations}] waiting for self-play: "
                    f"replay={len(replay)} +0 {elapsed:.1f}s"
                )
            else:
                avg_loss, avg_pl, avg_vl, executed_steps, inner_stop = (
                    runtime_hooks.train_epoch(
                        model,
                        optimizer,
                        replay,
                        cfg,
                        device,
                        train_steps,
                        backend=backend,
                        inner_stop_cfg=inner_stop_cfg,
                    )
                )
                elapsed = time.time() - t0
                if outer_stopper:
                    should_early_stop = outer_stopper.step(avg_loss)
                # P03: current_actor_generation is now hoisted up before
                # the SGD-fired branch (see comment ~50 lines above) so
                # it's available to both freshness_summary and the entry
                # dict. The recomputation here is intentionally redundant
                # to keep the SGD-fired branch self-contained for ease of
                # review; it always evaluates to the same value.
                current_actor_generation = int(
                    getattr(bg_worker, "actor_generation", iteration)
                    if bg_worker is not None
                    else iteration
                )
                entry.update(
                    {
                        "loss": round(avg_loss, 4),
                        "p_loss": round(avg_pl, 4),
                        "v_loss": round(avg_vl, 4),
                        "loss_ema": runtime_hooks.round_or_none(
                            outer_stopper.loss_ema if outer_stopper else None
                        ),
                        "replay": len(replay),
                        "new_pos": n_new,
                        "train_executed": bool(executed_steps > 0),
                        "train_steps": executed_steps,
                        "planned_train_steps": train_steps,
                        "time_s": round(elapsed, 1),
                        "pos_per_s": round(n_new / max(elapsed, 0.1), 1),
                        "avg_pflip": round(avg_pflip, 4)
                        if avg_pflip is not None
                        else None,
                        "replay_freshness": round(
                            runtime_hooks.replay_metrics.freshness(n_new, len(replay)),
                            4,
                        ),
                        # P03: principled exponential-decay freshness.
                        # See ReplayMetrics.freshness_summary docstring.
                        "replay_freshness_summary": (
                            runtime_hooks.replay_metrics.freshness_summary(
                                replay, current_actor_generation
                            )
                            if hasattr(
                                runtime_hooks.replay_metrics, "freshness_summary"
                            )
                            else None
                        ),
                        "policy_entropy": round(
                            runtime_hooks.replay_metrics.policy_entropy(replay), 3
                        ),
                        "value_std": round(
                            runtime_hooks.replay_metrics.value_std(replay), 4
                        ),
                        "replay_search_summary": runtime_hooks.replay_metrics.search_summary(
                            replay
                        ),
                        "actor_generation": current_actor_generation,
                        "replay_actor_gen_hist": (
                            # Not all test stubs provide this helper; fall back
                            # to an empty histogram when it is unavailable.
                            runtime_hooks.replay_metrics.actor_generation_histogram(
                                replay
                            )
                            if hasattr(
                                runtime_hooks.replay_metrics,
                                "actor_generation_histogram",
                            )
                            else {}
                        ),
                    }
                )
                if inner_stop is not None:
                    entry["inner_stop"] = inner_stop
                print(
                    f"[{iteration + 1:>3}/{args.iterations}] loss={avg_loss:.4f} "
                    f"(p={avg_pl:.4f} v={avg_vl:.4f}) lr={lr:.5f} replay={len(replay)} "
                    f"+{n_new} steps={executed_steps}/{train_steps} {elapsed:.1f}s"
                )
        else:
            elapsed = time.time() - t0
            entry.update(
                {
                    # Always emit loss / train_executed / train_steps so
                    # train_log.jsonl parses as a uniform time series.
                    "loss": None,
                    "train_executed": False,
                    "train_steps": 0,
                    "planned_train_steps": 0,
                    "replay": len(replay),
                    "new_pos": n_new,
                    "time_s": round(elapsed, 1),
                    "pos_per_s": round(n_new / max(elapsed, 0.1), 1),
                    "replay_search_summary": runtime_hooks.replay_metrics.search_summary(
                        replay
                    ),
                }
            )
            print(
                f"[{iteration + 1:>3}/{args.iterations}] filling replay: {len(replay)}/{cfg['batch']} +{n_new} {elapsed:.1f}s"
            )

        # P9 (audit_codex_20260425.md W5): iteration-level actor refresh.
        # The prior per-iteration call was gated on `executed_steps > 0`,
        # which never fired during warmup or any iteration where SGD was
        # skipped (replay below batch threshold or planned train_steps==0)
        # — leaving the concurrent self-play worker on stale weights.
        # Lifting the call here makes the worker's actor_generation track
        # the learner's iteration boundary regardless of SGD path; replay
        # samples produced by the worker carry the matching tag, which
        # `actor_generation_histogram` aggregates per row.
        if bg_worker is not None:
            bg_worker.update_model(actor_source)

        if online_tuner is not None:
            runtime_overrides = online_tuner.observe(
                iteration,
                n_new,
                time.time() - t0,
                entry.get("train_steps") or 0,
                len(replay),
                bg_worker,
            )
            if runtime_overrides:
                entry["runtime_tune"] = dict(runtime_overrides)
                changes = ", ".join(f"{k}={v}" for k, v in runtime_overrides.items())
                print(f"  [AutoTune] iter {iteration + 1}: adjusted {changes}")

        if bg_worker is not None:
            telemetry_fn = getattr(bg_worker, "telemetry", None)
            try:
                selfplay_telemetry = (
                    telemetry_fn() if callable(telemetry_fn) else bg_worker.status()
                )
            except Exception:
                selfplay_telemetry = bg_worker.status()
            entry["selfplay_telemetry"] = selfplay_telemetry
            if (
                isinstance(selfplay_telemetry, dict)
                and selfplay_telemetry.get("last_progress_age_s") is not None
            ):
                entry["selfplay_queue_latency_s"] = round(
                    float(selfplay_telemetry.get("last_progress_age_s") or 0.0),
                    3,
                )

        if (iteration + 1) % 5 == 0:
            _save_model_checkpoint(backend, model, torch, latest_model_path, cfg)
            replay.save(replay_path)
            print(f"  Checkpoint: {latest_model_path} (replay={len(replay)})")

        if (
            training_evaluator
            and (iteration + 1) % args.eval_interval == 0
            and game_factory
        ):
            print(f"  Evaluating gen_{iteration + 1} vs champion...")
            eval_search_manifest = _eval_runtime_mod.arena_search_manifest(
                cfg, args.eval_games
            )
            eval_search_manifest_hash = _eval_runtime_mod.arena_search_manifest_hash(
                cfg, args.eval_games
            )
            bg_pause_requested = False
            cand_eng = None
            champ_eng = None
            if bg_worker and args.eval_selfplay_isolation:
                bg_pause_requested = True
                if not bg_worker.pause(wait=True):
                    raise RuntimeError(
                        "background self-play failed to pause for evaluation"
                    )
            try:
                candidate_name = f"gen_{iteration + 1}"
                candidate_model_path = os.path.join(base_dir, f"{candidate_name}.pt")
                _save_model_checkpoint(backend, model, torch, candidate_model_path, cfg)
                candidate_model_hash = _sha256_file(candidate_model_path)
                candidate_actor_template = (
                    runtime_hooks.load_actor_source_from_checkpoint(
                        candidate_model_path,
                        cfg,
                        device,
                        backend_preference=backend.name
                        if backend is not None
                        else "torch",
                        backend_template=backend,
                    )
                )
                if rust_ok:

                    def cand_factory(
                        candidate_name=candidate_name,
                        candidate_actor_template=candidate_actor_template,
                    ):
                        return runtime_hooks.rust_nn_evaluator_engine_cls(
                            candidate_name,
                            cfg,
                            runtime_hooks.clone_actor_model(candidate_actor_template),
                            device,
                            args.rust_binary,
                        )

                else:
                    print(
                        "  [WARN] Rust binary not found, using TreeMCTS for evaluation (NOT benchmark-grade)"
                    )

                    def cand_factory(
                        candidate_name=candidate_name,
                        candidate_actor_template=candidate_actor_template,
                    ):
                        return runtime_hooks.tree_mcts_engine_cls(
                            candidate_name,
                            cfg,
                            runtime_hooks.clone_actor_model(candidate_actor_template),
                            device,
                        )

                cand_eng = cand_factory()
                champion_actor = runtime_hooks.clone_actor_model(actor_source)
                if os.path.exists(best_model_path):
                    champion_actor = runtime_hooks.load_actor_source_from_checkpoint(
                        best_model_path,
                        cfg,
                        device,
                        backend_preference=backend.name
                        if backend is not None
                        else "torch",
                        backend_template=backend,
                    )
                champion_actor_template = runtime_hooks.clone_actor_model(
                    champion_actor
                )
                if rust_ok:

                    def champ_factory(
                        champion_actor_template=champion_actor_template,
                    ):
                        return runtime_hooks.rust_nn_evaluator_engine_cls(
                            "champion",
                            cfg,
                            runtime_hooks.clone_actor_model(champion_actor_template),
                            device,
                            args.rust_binary,
                        )

                else:

                    def champ_factory(
                        champion_actor_template=champion_actor_template,
                    ):
                        return runtime_hooks.tree_mcts_engine_cls(
                            "champion",
                            cfg,
                            runtime_hooks.clone_actor_model(champion_actor_template),
                            device,
                        )

                champ_eng = champ_factory()
                if not eval_workers_autotuned and not (
                    hasattr(cand_eng, "select_moves_batch")
                    and hasattr(champ_eng, "select_moves_batch")
                ):
                    tuned_workers, eval_benchmarks = (
                        runtime_hooks.benchmark_eval_parallel_workers(
                            hw,
                            cfg,
                            args.eval_games,
                            cand_factory,
                            champ_factory,
                            game_factory,
                            eval_autotune_profile_path,
                        )
                    )
                    training_evaluator.cfg.parallel_workers = tuned_workers
                    eval_workers_autotuned = True
                    print(
                        f"  [EvalAutoTune] workers={tuned_workers} "
                        f"({len([b for b in eval_benchmarks if 'games_per_s' in b])} candidates benchmarked)"
                    )
                    entry["eval_worker_tune"] = {
                        "workers": tuned_workers,
                        "benchmarks": eval_benchmarks,
                    }
                elif not eval_workers_autotuned:
                    training_evaluator.cfg.parallel_workers = 1
                    eval_workers_autotuned = True
                    entry["eval_worker_tune"] = {
                        "mode": "batched_rust",
                        "workers": 1,
                        "benchmarks": [],
                    }
                    print(
                        "  [EvalAutoTune] batched Rust evaluation active (worker autotune skipped)"
                    )
                eval_kwargs = dict(
                    candidate=cand_eng,
                    champion=champ_eng,
                    game_factory=game_factory,
                    candidate_id=candidate_name,
                    generation=iteration + 1,
                    candidate_factory=cand_factory,
                    champion_factory=champ_factory,
                )
                if cfg.get("fair_opening"):
                    from quartz.fair_openings import load_or_generate_opening_book

                    eval_kwargs["opening_book"] = load_or_generate_opening_book(
                        args.game,
                        cfg,
                        count=max(16, int(args.eval_games) // 2),
                        seed=int(args.seed),
                    )
                eval_result = training_evaluator.evaluate_checkpoint(**eval_kwargs)
            finally:
                if bg_worker and args.eval_selfplay_isolation and bg_pause_requested:
                    bg_worker.resume()
                    print("  [BG] Self-play resumed after evaluation")
                if cand_eng is not None:
                    try:
                        cand_eng.reset()
                    except Exception:
                        pass
                if champ_eng is not None:
                    try:
                        champ_eng.reset()
                    except Exception:
                        pass
            eval_valid = bool(getattr(eval_result, "valid_eval", True))
            eval_invalid_reason = getattr(eval_result, "invalid_reason", None)
            v = eval_result.promotion.get("verdict", "?")
            sr = eval_result.tally.get("score_rate", 0) if eval_result.tally else 0
            elo_d = eval_result.elo.get("delta", 0) if eval_result.elo else 0
            pub = (
                eval_result.published.get("candidate_abs")
                if eval_result.published
                else None
            )
            champ_pub = (
                eval_result.published.get("champion_abs")
                if eval_result.published
                else None
            )
            elo_gap = (
                eval_result.published.get("delta") if eval_result.published else None
            )
            if eval_valid:
                latest_eval.update(
                    {
                        "published_elo": pub,
                        "champion_elo": champ_pub,
                        "elo_gap": elo_gap,
                        "delta_elo": elo_d,
                        "score_rate": sr,
                        "eval_verdict": v,
                    }
                )
                print(
                    f"  Eval: {v} | sr={sr:.3f} | ΔElo={elo_d:+.0f} | AbsElo={pub} | ChampElo={champ_pub}"
                )
                if v == "promote":
                    saw_promotion = True
                    best_checkpoint_bootstrap = False
                    shutil.copy2(candidate_model_path, best_model_path)
                    _write_checkpoint_status(
                        base_dir,
                        latest_model_path,
                        best_model_path,
                        best_checkpoint_bootstrap=best_checkpoint_bootstrap,
                        saw_promotion=saw_promotion,
                    )
                    print(f"  ★ PROMOTED: gen_{iteration + 1} is new champion!")
            else:
                entry["eval_invalid_reason"] = str(
                    eval_invalid_reason or "invalid evaluation"
                )
                print(f"  [EvalInvalid] {entry['eval_invalid_reason']}")
            log_f.write(
                json.dumps(
                    runtime_hooks.make_json_safe(
                        {
                            "_type": "eval",
                            "iter": iteration + 1,
                            "candidate_model_path": candidate_model_path,
                            "candidate_model_sha256": candidate_model_hash,
                            "search_manifest": eval_search_manifest,
                            "search_manifest_hash": eval_search_manifest_hash,
                            "valid_eval": eval_valid,
                            "invalid_reason": eval_invalid_reason,
                            "verdict": v,
                            "score_rate": sr,
                            "delta_elo": elo_d,
                            "published_elo": pub,
                            "champion_elo": champ_pub,
                            "elo_gap": elo_gap,
                            "games": eval_result.tally.get("scored", 0)
                            if eval_result.tally
                            else 0,
                            "errors": eval_result.tally.get("errors", 0)
                            if eval_result.tally
                            else 0,
                            "voids": eval_result.tally.get("voids", 0)
                            if eval_result.tally
                            else 0,
                        }
                    )
                )
                + "\n"
            )
            log_f.flush()

        entry.update(
            {
                "published_elo": latest_eval["published_elo"],
                "champion_elo": latest_eval["champion_elo"],
                "elo_gap": latest_eval["elo_gap"],
                "delta_elo": latest_eval["delta_elo"],
                "score_rate": latest_eval["score_rate"],
                "eval_verdict": latest_eval["eval_verdict"],
            }
        )
        log_f.write(json.dumps(runtime_hooks.make_json_safe(entry)) + "\n")
        log_f.flush()

        if should_early_stop:
            print(
                f"\n  Early stopping at iter {iteration + 1} (patience={args.patience})"
            )
            break

    log_f.close()
    if bg_worker:
        bg_worker.stop()
    _save_model_checkpoint(backend, model, torch, latest_model_path, cfg)
    replay.save(replay_path)
    _write_checkpoint_status(
        base_dir,
        latest_model_path,
        best_model_path,
        best_checkpoint_bootstrap=best_checkpoint_bootstrap,
        saw_promotion=saw_promotion,
    )
    if runtime_hooks.generate_training_plots(log_path, base_dir):
        print(
            f"  Plots: {os.path.join(base_dir, 'training_loss.png')}"
            f" | {os.path.join(base_dir, 'training_elo.png')}"
        )
    print(f"\nDone. Model: {latest_model_path}")
