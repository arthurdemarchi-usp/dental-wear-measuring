from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

# The single home of the measurement threshold in this repository: it is the
# neutral band `distances_to_colors` paints green and the cutoff `pct_wear`
# counts. A domain invariant of the measurement, not deployment configuration.
#
# The app repository declares the same threshold in
# `frontend/src/lib/wearStatistics.json`, its English explanations mirror these
# `how_to_read` lines, and its `tests/test_wear_statistics_contract.py` pins
# both — so a change here has to be made there too.
WEAR_THRESHOLD_MM = 0.02

LEGEND_SHEET_NAME = "Legend"

# The sheet that records the comparisons the driver did not make: one row per
# arch that has nothing to compare. A fixed title like the legend's, so a patient
# id may not take it either — Excel compares sheet titles case-insensitively, and
# a patient sheet over it would hide the record of what is missing.
NOT_MEASURED_SHEET_NAME = "Not measured"

# Every title the driver writes for itself, and therefore every title a patient
# sheet may not take.
RESERVED_SHEET_NAMES: Tuple[str, ...] = (
    LEGEND_SHEET_NAME,
    NOT_MEASURED_SHEET_NAME,
)

# The slot a statistic's explanation uses to place the threshold in its text.
THRESHOLD_SLOT = "{threshold}"


class SheetNameCollisionError(ValueError):
    """A patient ID would collide with a sheet title the driver writes."""


class ThresholdSlotError(ValueError):
    """A statistic's explanation still holds an unfilled placeholder."""


@dataclass(frozen=True)
class Statistic:
    key: str
    unit: str
    how_to_read: str


STATISTICS: Tuple[Statistic, ...] = (
    Statistic(
        key="max_gain",
        unit="mm",
        how_to_read=(
            "Largest positive distance: the point where the follow-up surface "
            "sits highest above the baseline — material gain."
        ),
    ),
    Statistic(
        key="error_mean_loss",
        unit="mm",
        how_to_read=(
            "Average depth of loss, counted only over the points that lost "
            "material."
        ),
    ),
    Statistic(
        key="average_wear",
        unit="mm",
        how_to_read=(
            "Mean of every signed distance with loss and gain added together; "
            "the two cancel each other out."
        ),
    ),
    Statistic(
        key="median_wear",
        unit="mm",
        how_to_read=(
            "Median of every signed distance: the middle value, which a few "
            "extreme points cannot pull."
        ),
    ),
    Statistic(
        key="standard_deviation",
        unit="mm",
        how_to_read=(
            "How far the signed distances spread around the mean: high means "
            "an uneven displacement, low means an even one."
        ),
    ),
    Statistic(
        key="max_loss",
        unit="mm",
        how_to_read="Deepest loss: the single lowest signed value.",
    ),
    Statistic(
        key="area",
        unit="mm²",
        how_to_read="Surface area of the baseline tooth, not the area that wore.",
    ),
    Statistic(
        key="volume",
        unit="mm³",
        how_to_read=(
            "Signed distances integrated over the baseline surface: negative "
            "is net loss, positive is net gain."
        ),
    ),
    Statistic(
        key="pct_wear",
        unit="%",
        how_to_read=(
            "Percentage of the measured points that sit more than {threshold} "
            "mm deeper than in the baseline."
        ),
    ),
    Statistic(
        key="mad",
        unit="mm",
        how_to_read=(
            "Mean absolute deviation: how far the average point sits from the "
            "mean — a spread measure, not a loss measure."
        ),
    ),
)


def explain(statistic: Statistic, threshold: str) -> str:
    """The statistic's explanation with its threshold slot filled."""
    explanation = statistic.how_to_read.replace(THRESHOLD_SLOT, threshold)
    # A surviving brace is a broken slot, not prose: without this check a typo
    # in the slot ships a placeholder to the clinician reading the workbook.
    if "{" in explanation:
        raise ThresholdSlotError(
            f"Statistic {statistic.key!r} still holds a placeholder once the "
            f"threshold is substituted: {explanation!r}"
        )
    return explanation


@dataclass(frozen=True)
class LegendSheet:
    """The legend sheet's content, one field per kind of row it holds.

    The rows are kept apart because they are read differently: the note is one
    sentence spanning the table, the header labels the three columns, and each
    statistic row explains one of them.
    """

    note: str
    header: Tuple[str, str, str]
    statistics: Tuple[Tuple[str, str, str], ...]

    def frame(self) -> Tuple[Tuple[str, ...], ...]:
        """The sheet's cells: the note padded to the header's width, header, rows."""
        note_row = (self.note,) + ("",) * (len(self.header) - 1)
        return (note_row, self.header) + self.statistics


def legend_sheet(threshold_mm: float) -> LegendSheet:
    """The legend every workbook carries: the naming rule, and each statistic."""
    threshold = format(threshold_mm, "g")

    return LegendSheet(
        note=(
            "Each block's columns are named "
            "<arch>_<baseline>-<follow-up>_<column>, and this legend is "
            "written in English only."
        ),
        header=("Column", "Unit", "How to read"),
        statistics=tuple(
            (statistic.key, statistic.unit, explain(statistic, threshold))
            for statistic in STATISTICS
        ),
    )


def legend_is_current(
    existing_rows: Sequence[Sequence[object]], threshold_mm: float
) -> bool:
    """True when the stored cells are exactly the legend this build writes.

    A read-only workbook hands back ``None`` for an empty cell, so every cell is
    normalized to text before the comparison.
    """
    stored = tuple(
        tuple("" if cell is None else str(cell) for cell in row)
        for row in existing_rows
    )
    return stored == legend_sheet(threshold_mm).frame()


def legend_sheet_title(existing_sheet_names: Sequence[str]) -> Optional[str]:
    """The workbook's title for the legend sheet, or ``None`` when it has none.

    Excel compares sheet titles case-insensitively, so this comparison does too.
    """
    legend_name = LEGEND_SHEET_NAME.casefold()
    for name in existing_sheet_names:
        if name.casefold() == legend_name:
            return name
    return None


def needs_legend(existing_sheet_names: Sequence[str]) -> bool:
    """True when the workbook has no legend sheet, compared as Excel compares titles."""
    return legend_sheet_title(existing_sheet_names) is None


def assert_sheet_name_available(patient_id: str) -> None:
    """Reject a patient ID that would collide with a title the driver writes."""
    for reserved in RESERVED_SHEET_NAMES:
        if patient_id.casefold() == reserved.casefold():
            raise SheetNameCollisionError(
                f"Patient ID {patient_id!r} collides with the reserved sheet "
                f"name {reserved!r}."
            )
