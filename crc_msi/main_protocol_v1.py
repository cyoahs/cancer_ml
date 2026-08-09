from __future__ import annotations

from . import main_legacy


def build_parser():
    parser = main_legacy.build_parser()
    subparsers_action = next(
        action
        for action in parser._actions
        if hasattr(action, "choices") and action.choices
    )
    features = subparsers_action.choices["features"]
    train = subparsers_action.choices["train"]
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
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
