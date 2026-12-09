"""Data models for the reading comprehension question generation benchmark."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

NonEmptyStr = Annotated[str, Field(min_length=1)]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class TextRecord(BaseModel):
    """
    One passage and its metadata, as entered in the workbook's ``Texts`` sheet.
    """

    model_config = ConfigDict(extra="forbid")

    text_id: NonEmptyStr
    text_title: str | None = None
    text_content: NonEmptyStr
    text_type: str | None = None
    country_code: str | None = None
    language_iso_code: NonEmptyStr
    grade: PositiveInt
    source: str | None = None
    source_url: str | None = None
    word_count: str | None = None
    page_count: str | None = None
    source_grade_label: str | None = None
    is_adaptation: str | None = None
    adaptation_source: str | None = None
    has_images: str | None = None


class BenchmarkItem(BaseModel):
    """
    One benchmark item, the minimal input a run needs.
    """

    model_config = ConfigDict(extra="forbid")

    benchmark_item_id: NonEmptyStr
    text_content: NonEmptyStr
    language: NonEmptyStr
    grade: PositiveInt


class QAPair(BaseModel):
    """One question and its answers, as extracted from a model response.

    ``answers`` is the list of correct answers the model gave, in its order. It holds
    one or more non-empty strings; extraction keeps it as a list and never joins it.
    """

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    answers: Annotated[list[NonEmptyStr], Field(min_length=1)]
