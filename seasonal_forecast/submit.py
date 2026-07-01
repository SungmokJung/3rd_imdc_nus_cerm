"""Upload forecasts to the Mosqlimate platform (IMDC 2026) via the ``mosqlient`` API.

Why this file exists
--------------------
The IMDC platform does **not** ingest CSVs committed to the repo. Predictions are
registered through ``mosqlient.upload_prediction`` — **one DataFrame per geographic
unit** (one state, or one city), tagged with the disease, the administrative level,
the unit geocode, and the git commit hash of the model code. See the official
template's Python demo notebook:
https://github.com/Mosqlimate-project/imdc_template_2026

Our pipeline writes *bundled* per-track CSVs in
``deliverables/<disease>_<level>/submission/<track>_<season>.csv`` that carry a
``uf`` column (the state abbreviation, or the 7-digit IBGE city geocode) plus the
nine quantile columns. This script slices each bundled CSV into the per-unit frames
the API expects (dropping ``uf``, keeping ``date, pred, lower_95 … upper_95``) and
uploads each one.

What the API wants per call (from the demo notebook's parameter table)
----------------------------------------------------------------------
* ``disease``         — ICD-10 code: dengue = ``A90``, chikungunya = ``A92.0``.
* ``case_definition`` — ``"probable"`` (the IMDC scores probable cases / ``casprov``).
* ``adm_level``       — 1 = state, 2 = municipality. Fill **only** the matching geocode:
                        state → ``adm_1`` (2-digit UF code), city → ``adm_2`` (7-digit IBGE).
* ``commit``          — git hash of the model code in the registered repository.
* ``repository``      — ``"{owner}/{repo}"`` of your registered model repo.
* ``prediction``      — DataFrame with columns
                        ``date, pred, lower_95, lower_90, lower_80, lower_50,
                        upper_50, upper_80, upper_90, upper_95`` (no ``uf`` column).

Deadlines (IMDC 2026 calendar — https://sprint.mosqlimate.org/calendar/)
* Validation round (the 4 seasons 2022-23 … 2025-26): **2026-07-01**.
* 2026-2027 forecast: **2026-09-10**.

Usage
-----
    # 1. Always dry-run first — prints every planned upload, calls nothing:
    uv run python -m seasonal_forecast.submit --dry-run

    # 2. Validation phase (the 4 past seasons), all four tracks, for real:
    uv run python -m seasonal_forecast.submit \
        --phase validation \
        --repository <owner>/3rd_imdc_<inst>_<team>

    # 3. The live 2026-2027 forecast:
    uv run python -m seasonal_forecast.submit \
        --phase forecast \
        --repository <owner>/3rd_imdc_<inst>_<team>

    # one track only / a specific commit:
    uv run python -m seasonal_forecast.submit --track dengue_state --commit <hash> ...

Configuration
-------------
* ``API_KEY``         — your platform key. Read from the environment or a ``.env`` file
                        in the repo root (never commit it; ``.env`` is gitignored).
* ``MOSQ_REPOSITORY`` — default for ``--repository`` (so you can omit the flag).
* ``--commit``        — defaults to the current ``git rev-parse HEAD``. **Push that
                        commit to the public repo before uploading** — the platform
                        links predictions to a public commit hash.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .config import DISEASES, LEVELS, ROOT, UF_CODE_TO_ABBR

# --------------------------------------------------------------------------- #
# Fixed challenge mappings
# --------------------------------------------------------------------------- #
DELIVERABLES_DIR = ROOT / "deliverables"

DISEASE_ICD = {"dengue": "A90", "chikungunya": "A92.0"}
ADM_LEVEL = {"state": 1, "city": 2}
ABBR_TO_UF_CODE = {abbr: code for code, abbr in UF_CODE_TO_ABBR.items()}
CASE_DEFINITION = "probable"  # the IMDC uses probable cases (Infodengue `casprov`)

# the prediction-frame columns the API expects, in the documented order (no `uf`)
API_COLUMNS = [
    "date", "pred",
    "lower_95", "lower_90", "lower_80", "lower_50",
    "upper_50", "upper_80", "upper_90", "upper_95",
]

# season labels = the suffix of each submission CSV filename
VALIDATION_SEASONS = ["2022-2023", "2023-2024", "2024-2025", "2025-2026"]
FORECAST_SEASON = "2026-2027"

# all four challenge tracks (mandatory dengue-state + the three optional tracks)
ALL_TRACKS = [f"{disease}_{level}" for disease in DISEASES for level in LEVELS]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_dotenv_api_key() -> str | None:
    """Return API_KEY from the environment, falling back to a .env file in the repo root."""
    if os.getenv("API_KEY"):
        return os.environ["API_KEY"]
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip() == "API_KEY":
                return value.strip().strip('"').strip("'")
    return None


def current_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def adm_params(level: str, unit: str) -> dict:
    """Map a unit (state abbreviation or 7-digit city geocode) to API adm_* params.

    The platform requires ``adm_1`` (the 2-digit UF code) for **both** levels — the API
    rejects a city upload with "adm_1 is required when adm_level is 1 or higher" if it is
    null. ``adm_2`` (7-digit IBGE geocode) is filled only for cities. A city's parent UF
    is the first two digits of its geocode (e.g. 1200203 -> 12 = AC = geocode // 100000).
    """
    if level == "state":
        return {"adm_level": 1, "adm_1": ABBR_TO_UF_CODE[unit], "adm_2": None}
    geocode = int(unit)
    return {"adm_level": 2, "adm_1": geocode // 100000, "adm_2": geocode}


def iter_unit_frames(track: str, season: str, calm: bool = False):
    """Yield ``(disease, level, unit, frame)`` for each unit in a track/season CSV.

    ``calm=True`` reads the calmer variant in ``deliverables/<track>_calm/``; the CSV
    filenames inside are unchanged (``{track}_{season}.csv``).
    """
    disease, level = track.rsplit("_", 1)
    folder = f"{track}_calm" if calm else track
    csv = DELIVERABLES_DIR / folder / "submission" / f"{track}_{season}.csv"
    if not csv.exists():
        print(f"  ! missing {csv.relative_to(ROOT)} — skipped", file=sys.stderr)
        return
    df = pd.read_csv(csv)
    missing = [c for c in API_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv.name} is missing columns {missing}")
    for unit, group in df.groupby("uf"):
        frame = group[API_COLUMNS].reset_index(drop=True)
        yield disease, level, str(unit), frame


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Upload IMDC 2026 forecasts to the Mosqlimate platform via mosqlient."
    )
    parser.add_argument(
        "--phase", choices=["validation", "forecast", "all"], default="validation",
        help="validation = the 4 past seasons (due 2026-07-01); "
             "forecast = 2026-2027 (due 2026-09-10); all = both.",
    )
    parser.add_argument(
        "--season", action="append", default=None,
        help="Override --phase with explicit season label(s), e.g. --season 2023-2024 "
             "(repeatable).",
    )
    parser.add_argument(
        "--track", default=None,
        help=f"Comma-separated subset of {ALL_TRACKS}. Default: all four.",
    )
    parser.add_argument(
        "--repository", default=os.getenv("MOSQ_REPOSITORY"),
        help="Registered model repo 'owner/name' (or set MOSQ_REPOSITORY).",
    )
    parser.add_argument(
        "--commit", default=None,
        help="Git commit hash of the model code (default: current HEAD).",
    )
    parser.add_argument(
        "--description", default=None,
        help="Optional override for the per-prediction description.",
    )
    parser.add_argument(
        "--unpublished", action="store_true",
        help="Upload with published=False (private to you).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print every planned upload and call nothing. Do this first.",
    )
    parser.add_argument(
        "--calm", action="store_true",
        help="Upload the calmer variant (reads deliverables/<track>_calm/) instead of the default.",
    )
    args = parser.parse_args(argv)

    # which seasons / tracks
    if args.season:
        seasons = list(args.season)
    elif args.phase == "validation":
        seasons = list(VALIDATION_SEASONS)
    elif args.phase == "forecast":
        seasons = [FORECAST_SEASON]
    else:
        seasons = [*VALIDATION_SEASONS, FORECAST_SEASON]

    if args.track:
        tracks = [t.strip() for t in args.track.split(",")]
        unknown = [t for t in tracks if t not in ALL_TRACKS]
        if unknown:
            parser.error(f"unknown track(s) {unknown}; choose from {ALL_TRACKS}")
    else:
        tracks = list(ALL_TRACKS)

    commit = args.commit or current_commit()
    print(f"Phase   : {args.phase}  seasons={seasons}")
    print(f"Tracks  : {tracks}{'  (calm variant)' if args.calm else ''}")
    print(f"Repo    : {args.repository or '(unset)'}")
    print(f"Commit  : {commit or '(unknown)'}")
    print(f"Mode    : {'DRY-RUN (no API calls)' if args.dry_run else 'LIVE UPLOAD'}\n")

    # build the work list (also drives the dry-run preview)
    plan = []
    for track in tracks:
        for season in seasons:
            for disease, level, unit, frame in iter_unit_frames(track, season, args.calm):
                plan.append((track, season, disease, level, unit, frame))

    if not plan:
        print("Nothing to upload — no matching CSVs found.", file=sys.stderr)
        return 1

    print(f"{len(plan)} predictions to upload "
          f"({len(tracks)} track(s) × {len(seasons)} season(s) × units).\n")

    if args.dry_run:
        for track, season, disease, level, unit, frame in plan:
            p = adm_params(level, unit)
            print(f"  {track:22s} {season}  unit={unit:>8s}  "
                  f"adm_level={p['adm_level']} adm_1={p['adm_1']} adm_2={p['adm_2']}  "
                  f"rows={len(frame)} disease={DISEASE_ICD[disease]}")
        print("\nDry-run only. Re-run without --dry-run to upload.")
        return 0

    # live upload — validate config and import mosqlient lazily
    if not args.repository:
        parser.error("--repository (or MOSQ_REPOSITORY) is required for a live upload.")
    if not commit:
        parser.error("could not determine a commit hash; pass --commit explicitly.")
    api_key = load_dotenv_api_key()
    if not api_key:
        parser.error("API_KEY not found in environment or .env — set it before uploading.")
    try:
        from mosqlient import upload_prediction
    except ImportError as exc:
        parser.error(
            f"could not import mosqlient ({exc}). Install the submit extra with:\n"
            "    uv sync --extra submit\n"
            "then run with the extra active:\n"
            "    uv run --extra submit python -m seasonal_forecast.submit ..."
        )

    published = not args.unpublished
    ok, failed = 0, []
    for i, (track, season, disease, level, unit, frame) in enumerate(plan, 1):
        params = adm_params(level, unit)
        description = args.description or (
            f"{disease} {level} {season} — stacked seasonal forecast (IMDC 2026)"
        )
        try:
            res = upload_prediction(
                api_key=api_key,
                repository=args.repository,
                description=description,
                commit=commit,
                disease=DISEASE_ICD[disease],
                case_definition=CASE_DEFINITION,
                published=published,
                prediction=frame,
                **params,
            )
            ok += 1
            print(f"  [{i}/{len(plan)}] OK   {track} {season} unit={unit} -> {res}")
        except Exception as exc:  # noqa: BLE001 — report and keep going
            failed.append((track, season, unit, str(exc)))
            print(f"  [{i}/{len(plan)}] FAIL {track} {season} unit={unit}: {exc}",
                  file=sys.stderr)

    print(f"\nDone: {ok} uploaded, {len(failed)} failed.")
    if failed:
        print("Failures:", file=sys.stderr)
        for track, season, unit, err in failed:
            print(f"  {track} {season} {unit}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
