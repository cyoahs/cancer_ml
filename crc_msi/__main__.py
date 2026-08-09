from __future__ import annotations

import os

# PyTorch reads this setting when CUDA/cuBLAS is initialized. Keep it ahead
# of main_legacy because that module imports the training stack (and torch).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json

from . import main_legacy


def _mark_synthetic_smoke(args) -> None:
    main_legacy.command_smoke(args)
    result_dir = args.output.resolve() / "results"
    for name in ("run_metadata.json", "experiment_results.json"):
        path = result_dir / name
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["analysis_type"] = "synthetic_smoke_test"
            payload["not_real_experimental_results"] = True
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    report = result_dir / "REPORT.md"
    if report.exists():
        content = report.read_text(encoding="utf-8")
        report.write_text(
            "> **合成 smoke 测试：以下数字不是真实实验结果。**\n\n"
            + content,
            encoding="utf-8",
        )


def build_parser():
    parser = main_legacy.build_parser()
    subparsers_action = next(
        action
        for action in parser._actions
        if hasattr(action, "choices") and action.choices
    )
    features = subparsers_action.choices["features"]
    train = subparsers_action.choices["train"]
    smoke = subparsers_action.choices["smoke"]
    for action in features._actions:
        if action.dest == "batch_size":
            action.default = 32
        elif action.dest == "seed":
            action.default = 20260725
    for action in train._actions:
        if action.dest == "seed":
            action.default = 20260725
        elif action.dest == "target_sensitivity":
            action.default = 0.95
    smoke.set_defaults(func=_mark_synthetic_smoke)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
