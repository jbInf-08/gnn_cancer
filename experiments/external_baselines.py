"""Published baselines that experiment scripts may compare against.

Earlier versions of several scripts in ``experiments/`` and ``legacy/``
hard-coded a "paper" result (GCN 0.918, GraphSAGE 0.938, GAT 0.954 accuracy)
and reported improvements over it. No citation for those numbers exists
anywhere in this repository and no source could be identified, so they were
removed. Scripts that compared against them now call ``get_paper_baseline()``,
which raises until a sourced baseline is configured here.

Every entry MUST be a result that the cited paper reports for this task and
comparable data. Shape (scripts read either 'f1' or 'f1_score')::

    PAPER_BASELINE = {
        'GCN': {'accuracy': ..., 'precision': ..., 'recall': ...,
                'f1': ..., 'f1_score': ...,
                'citation': 'Author et al. (Year), Journal, doi:...'},
    }
"""

PAPER_BASELINE = {}


class MissingBaselineError(RuntimeError):
    """Raised when a script asks for a baseline that has no source."""


def get_paper_baseline():
    """Return the configured baseline without citations, or raise."""
    if not PAPER_BASELINE:
        raise MissingBaselineError(
            "No sourced paper baseline is configured. The numbers this script "
            "used to compare against had no citation and were removed. Add a "
            "cited entry to PAPER_BASELINE in experiments/external_baselines.py "
            "to re-enable the comparison."
        )
    for model, vals in PAPER_BASELINE.items():
        if not vals.get("citation"):
            raise MissingBaselineError(
                f"Baseline for {model!r} has no 'citation'; refusing to use it."
            )
    return {
        model: {k: v for k, v in vals.items() if k != "citation"}
        for model, vals in PAPER_BASELINE.items()
    }
