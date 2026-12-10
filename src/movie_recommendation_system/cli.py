"""Command-line interface: ``movie-recommender <command>``."""

import argparse
import re

from movie_recommendation_system import __version__

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smhd]?)$")
_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def duration(value: str) -> float:
    """Parse ``90``, ``30s``, ``15m``, ``6h`` or ``1d`` into seconds."""
    match = _DURATION.match(value.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"invalid duration {value!r}; use e.g. 30m, 6h or 1d")
    return float(match.group(1)) * _UNIT_SECONDS[match.group(2)]


def _add_train_params(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embedding-size", type=int, default=50, help="Size of the embedding vectors.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train the model.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="movie-recommender",
        description="Train, query and serve the movie recommendation model.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Migrate the database and make sure a model version is active.")
    _add_train_params(init)

    retrain = sub.add_parser("retrain", help="Retrain from MovieLens + collected feedback; promote if no worse.")
    retrain.add_argument("--force", action="store_true", help="Retrain even with few new signals.")
    retrain.add_argument("--min-new-signals", type=int, default=None,
                         help="New ratings/reactions/completed or abandoned watches needed (default: "
                              "MRS_MIN_NEW_SIGNALS or 100).")
    retrain.add_argument("--every", type=duration, default=None, metavar="DURATION",
                         help="Keep running, retraining every DURATION (e.g. 6h).")
    _add_train_params(retrain)

    train = sub.add_parser("train", help="Alias for `retrain --force`.")
    _add_train_params(train)

    activate = sub.add_parser("activate", help="Make a model version active (rollback).")
    activate.add_argument("model_version")

    sub.add_parser("versions", help="List model versions.")

    predict = sub.add_parser("predict", help="Print recommended movies for a user.")
    predict.add_argument("user_id", type=int, help="User to recommend movies for.")
    predict.add_argument("--top-k", type=int, default=5, help="Number of recommendations.")

    serve = sub.add_parser("serve", help="Run the API and web UI.")
    serve.add_argument("--host", default="127.0.0.1", help="Interface to bind.")
    serve.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    serve.add_argument("--reload", action="store_true", help="Reload on code changes (development).")
    serve.add_argument("--no-init", action="store_true", help="Skip initialization when it ran separately.")

    keys = sub.add_parser("api-key", help="Manage API keys.")
    key_sub = keys.add_subparsers(dest="key_command", required=True)
    create = key_sub.add_parser("create", help="Create a key (printed once).")
    create.add_argument("--name", required=True, help="Who or what uses the key.")
    create.add_argument("--admin", action="store_true", help="Also allow model management.")
    key_sub.add_parser("list", help="List keys.")
    revoke = key_sub.add_parser("revoke", help="Revoke a key by its prefix.")
    revoke.add_argument("prefix")

    db = sub.add_parser("db", help="Database migrations.")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    up = db_sub.add_parser("upgrade", help="Apply migrations.")
    up.add_argument("revision", nargs="?", default="head")
    down = db_sub.add_parser("downgrade", help="Revert migrations.")
    down.add_argument("revision", nargs="?", default="-1")
    rev = db_sub.add_parser("revision", help="Create a migration from model changes (development).")
    rev.add_argument("-m", "--message", required=True)
    db_sub.add_parser("current", help="Show the applied revision.")

    return parser


def _train_params(args):
    from movie_recommendation_system.pipelines.training import TrainParams

    return TrainParams(epochs=args.epochs, batch_size=args.batch_size, embedding_size=args.embedding_size)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init":
        from movie_recommendation_system.pipelines.bootstrap import init

        print(init(_train_params(args)))

    elif args.command in ("retrain", "train"):
        from movie_recommendation_system.pipelines.training import RetrainLocked, retrain, retrain_forever

        force = args.command == "train" or args.force
        kwargs = {"force": force, "min_new_signals": getattr(args, "min_new_signals", None),
                  "params": _train_params(args)}
        if getattr(args, "every", None):
            retrain_forever(args.every, **kwargs)
        try:
            print(retrain(**kwargs).message)
        except RetrainLocked as e:
            print(e)
            return 1

    elif args.command == "activate":
        from movie_recommendation_system import registry
        from movie_recommendation_system.db.engine import session_scope

        try:
            with session_scope() as session:
                registry.activate(session, args.model_version)
        except ValueError as e:
            print(e)
            return 1
        print(f"Model version {args.model_version} is active.")

    elif args.command == "versions":
        from sqlalchemy import select

        from movie_recommendation_system.db.engine import session_scope
        from movie_recommendation_system.db.tables import ModelVersion

        with session_scope() as session:
            rows = session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
            for r in rows:
                rmse = f"{r.rmse:.4f}" if r.rmse is not None else "-"
                print(f"{r.version:<24} {r.status:<9} rmse={rmse:<8} ratings={r.n_ratings:<7} "
                      f"users={r.n_users:<6} created={r.created_at:%Y-%m-%d %H:%M}")

    elif args.command == "predict":
        from movie_recommendation_system.recommend.engine import recommend

        titles = recommend(user_id=args.user_id, top_k=args.top_k)
        if not titles:
            print(f"No recommendations found for user {args.user_id}.")
        for rank, title in enumerate(titles, start=1):
            print(f"{rank}. {title}")

    elif args.command == "serve":
        import uvicorn

        from movie_recommendation_system.config import get_settings

        if args.reload and get_settings().env != "dev":
            parser.error("--reload requires MRS_ENV=dev")
        if not args.no_init:
            from movie_recommendation_system.pipelines.bootstrap import init

            print(init())

        uvicorn.run(
            "movie_recommendation_system.api.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )

    elif args.command == "api-key":
        from movie_recommendation_system.auth import api_keys
        from movie_recommendation_system.db.engine import session_scope

        with session_scope() as session:
            if args.key_command == "create":
                row, key = api_keys.create_api_key(session, args.name, args.admin)
                print(f"Created {'admin' if row.is_admin else 'service'} key {row.prefix!r} for {row.name!r}.")
                print("Store it now; it is not shown again:")
                print(key)
            elif args.key_command == "list":
                for row in api_keys.list_api_keys(session):
                    state = f"revoked {row.revoked_at:%Y-%m-%d}" if row.revoked_at else "active"
                    used = f"{row.last_used_at:%Y-%m-%d %H:%M}" if row.last_used_at else "never"
                    print(f"{row.prefix:<14} {'admin' if row.is_admin else 'service':<8} {state:<18} "
                          f"last used {used:<17} {row.name}")
            elif not api_keys.revoke_api_key(session, args.prefix):
                print(f"No active key with prefix {args.prefix!r}.")
                return 1
            else:
                print(f"Revoked {args.prefix!r}.")

    elif args.command == "db":
        from movie_recommendation_system.db import migrate

        if args.db_command == "upgrade":
            migrate.upgrade(args.revision)
        elif args.db_command == "downgrade":
            migrate.downgrade(args.revision)
        elif args.db_command == "revision":
            migrate.revision(args.message)
        else:
            migrate.current()

    return 0
