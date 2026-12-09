#!/usr/bin/env python3
"""Run the aggregation steps for result folders that are not in the scripts' built-in model lists
(release addition; the aggregation code is unchanged, only its module-level model lists are
extended at run time).

    python3 scripts/aggregate_with_extra_models.py --models my_model
    python3 scripts/aggregate_with_extra_models.py --models my_model --with-paper-models --zero-content

Steps: [zero_content_no_verbal.py --skip-tables] -> aggregate_delay_metrics.py ->
aggregate_timing_protocol.py (writes annotations/timing_protocol_* and annotations/bcr_by_cell.*).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))


def _extend(models: list[str], names: list[str], short: dict, keep_paper: bool) -> None:
    if keep_paper:
        models.extend(m for m in names if m not in models)
    else:
        models[:] = list(names)  # in place: other modules hold the same list object
    for m in names:
        short.setdefault(m, m)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="folders under results/")
    ap.add_argument("--with-paper-models", action="store_true",
                    help="also aggregate the 12 paper systems (their results must be present)")
    ap.add_argument("--zero-content", action="store_true",
                    help="first run zero_content_no_verbal.py (content 0 when no verbal response)")
    args = ap.parse_args()

    if args.zero_content:
        import zero_content_no_verbal as zc
        _extend(zc.MODELS, args.models, zc.MODEL_SHORT, args.with_paper_models)
        sys.argv = ["zero_content_no_verbal.py", "--skip-tables"]
        zc.main()

    import aggregate_delay_metrics as adm
    _extend(adm.MODELS, args.models, adm.MODEL_SHORT, args.with_paper_models)
    sys.argv = ["aggregate_delay_metrics.py", "--models", *adm.MODELS]
    rc = adm.main()
    if rc:
        return rc
    import aggregate_timing_protocol as atp  # binds adm.MODELS / adm.MODEL_SHORT
    return atp.main()


if __name__ == "__main__":
    raise SystemExit(main())
