"""
Check a benchmark folder's result files, then upload them to GCS.

The files are written by each benchmark's own writer (e.g.
benchmarks/<benchmark folder>/scripts/write_results_files.py), from the folder's
results_config.json. Each benchmark of the config goes to a dated folder, so earlier
uploads are kept:

    gs://fab-benchmarks-hub/benchmarks/<benchmark>/dt=YYYY-MM-DD/
        <benchmark>_metadata.json
        <benchmark>_metric_data.csv
        <benchmark>_response_data.csv

e.g. benchmarks/LK-en/dt=2026-11-20/LK-en_metric_data.csv. The date is today's in
UTC unless --date is given. Uploading twice on the same day overwrites that day's
files, with a warning for each one overwritten.

Before anything is uploaded, every file is checked against the schema
(results_files.check_result_files). Any error stops the run with nothing uploaded;
warnings are printed and the upload goes on. --dry-run runs the checks too.

Run from the repo root (drop --dry-run to upload):

    uv run python -m fab_benchmark_publisher.upload_results --dry-run \\
        --config benchmarks/linguistic_knowledge_benchmark/results_config.json \\
        --results-dir results/linguistic-knowledge
    ... --benchmark LK-sw        # only this benchmark (repeatable)

Credentials: run `gcloud auth application-default login` once and sign in with your
own Google account (README, "GCP local setup"). This is the recommended setup for
now; other options exist, such as impersonating a service account. The account needs
write access to the bucket ("Storage Object Admin", to allow overwriting).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Sequence
from pathlib import Path

from fab_benchmark_publisher.results_files import (
    FILE_SUFFIXES,
    check_result_files,
    load_results_config,
)

BUCKET = "fab-benchmarks-hub"
# Google Cloud project ID ("fab-benchmarks" is its display name), used by the storage
# client for quota and billing.
PROJECT_ID = "fab-benchmarks-485014"
# Path inside the bucket, from its root, under which the <benchmark>/ folders go.
# May contain '/' (e.g. "benchmarks/v2"); no leading or trailing '/'.
BUCKET_FOLDER = "benchmarks"


def planned_uploads(
    benchmark_slugs: Sequence[str],
    results_dir: Path,
    date: str,
    bucket_folder: str = BUCKET_FOLDER,
) -> list[tuple[Path, str, str]]:
    """(local file, object name, content type) of every file to upload, with object
    names <bucket_folder>/<benchmark>/dt=<date>/<file>."""
    bucket_folder = bucket_folder.strip("/")
    uploads = []
    for benchmark_slug in benchmark_slugs:
        folder = f"{benchmark_slug}/dt={date}"
        if bucket_folder:
            folder = f"{bucket_folder}/{folder}"
        for suffix in FILE_SUFFIXES:
            name = f"{benchmark_slug}{suffix}"
            content_type = (
                "application/json" if suffix.endswith(".json") else "text/csv"
            )
            uploads.append(
                (results_dir / benchmark_slug / name, f"{folder}/{name}", content_type)
            )
    return uploads


def check_all(config: dict, benchmark_slugs: Sequence[str], results_dir: Path) -> bool:
    """Check every benchmark's files, print the errors and warnings, and return
    whether there is no error."""
    all_errors = []
    for benchmark_slug in benchmark_slugs:
        errors, warnings = check_result_files(
            config, benchmark_slug, results_dir / benchmark_slug
        )
        for warning in warnings:
            print(f"WARNING: {warning}")
        all_errors.extend(errors)
    for error in all_errors:
        print(f"ERROR: {error}")
    return not all_errors


def upload(uploads: Sequence[tuple[Path, str, str]], bucket) -> list[str]:
    """Upload every file to `bucket` (a google.cloud.storage Bucket).

    Returns the object names that already existed and were overwritten.
    """
    overwritten = []
    for path, object_name, content_type in uploads:
        blob = bucket.blob(object_name)
        if blob.exists():
            overwritten.append(object_name)
            print(f"WARNING: overwriting gs://{bucket.name}/{object_name}")
        blob.upload_from_filename(str(path), content_type=content_type)
        print(f"{path} -> gs://{bucket.name}/{object_name}")
    return overwritten


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the arguments, check every file, then upload (or only print with
    --dry-run)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="the benchmark folder's results_config.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="folder holding one <benchmark>/ folder of files per benchmark",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        help="only upload this benchmark (repeatable; default: all in the config)",
    )
    parser.add_argument(
        "--date",
        type=dt.date.fromisoformat,
        default=None,
        help="date of the dt= folder, YYYY-MM-DD (default: today in UTC)",
    )
    parser.add_argument("--bucket", default=BUCKET)
    parser.add_argument(
        "--bucket-folder",
        default=BUCKET_FOLDER,
        help=f"path inside the bucket to upload under (default: {BUCKET_FOLDER})",
    )
    parser.add_argument(
        "--project-id", default=PROJECT_ID, help="Google Cloud project ID"
    )
    parser.add_argument("--dry-run", action="store_true", help="print, upload nothing")
    args = parser.parse_args(argv)
    date = (args.date or dt.datetime.now(dt.UTC).date()).isoformat()

    config = load_results_config(args.config)
    benchmark_slugs = [b["benchmark_slug"] for b in config["benchmarks"]]
    if args.benchmark:
        unknown = set(args.benchmark) - set(benchmark_slugs)
        if unknown:
            parser.error(
                f"--benchmark: not in {args.config.name}: {', '.join(sorted(unknown))}"
            )
        benchmark_slugs = [b for b in benchmark_slugs if b in args.benchmark]
    if not check_all(config, benchmark_slugs, args.results_dir):
        sys.exit("Nothing uploaded: fix the errors above and rewrite the files.")
    uploads = planned_uploads(
        benchmark_slugs, args.results_dir, date, args.bucket_folder
    )

    if args.dry_run:
        for path, object_name, _ in uploads:
            print(f"{path} -> gs://{args.bucket}/{object_name}")
        print(f"dry run: {len(uploads)} files, nothing uploaded")
        return

    from dotenv import load_dotenv
    from google.cloud import storage

    load_dotenv(".env")
    bucket = storage.Client(project=args.project_id).bucket(args.bucket)
    overwritten = upload(uploads, bucket)
    print(
        f"uploaded {len(uploads)} files to "
        f"gs://{args.bucket}/{args.bucket_folder.strip('/')}/"
    )
    if overwritten:
        print(f"WARNING: {len(overwritten)} files already existed and were overwritten")


if __name__ == "__main__":
    main()
