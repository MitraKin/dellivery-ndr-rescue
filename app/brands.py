"""Settings per brand, one TOML file each in config/brands: languages, what the bot may arrange, own sentences."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, ValidationError, field_validator

from app.agent.replies import ReplyKey, fields_of, fields_of_own, render
from app.agent.types import Allowed, Language

_DEFAULT_FOLDER = Path(__file__).resolve().parent.parent / "config" / "brands"

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Wording = dict[Language, dict[ReplyKey, str]]


class BrandFileError(Exception):
    """A brand file, or the folder of them, is wrong. The app must not start."""


@dataclass(frozen=True)
class Brand:
    """One brand's settings. The defaults allow everything, in every language, in our own words."""

    name: str
    languages: tuple[Language, ...] = tuple(Language)
    allowed: Allowed = Allowed()
    wording: Mapping[Language, Mapping[ReplyKey, str]] = field(default_factory=dict)

    def language(self, chosen: Language) -> Language:
        """The chosen language if the brand speaks it, otherwise the brand's first one."""
        return chosen if chosen in self.languages else self.languages[0]

    def render(self, language: Language, key: ReplyKey, **values: object) -> str:
        """One sentence: the brand's own if it has one for this language, otherwise ours."""
        language = self.language(language)
        return render(language, key, self.wording.get(language, {}).get(key), **values)


class Brands:
    """All brands that have a file, looked up by name."""

    def __init__(self, brands: Mapping[str, Brand]) -> None:
        self._brands = dict(brands)

    def get(self, name: str) -> Brand:
        """The brand's settings, whatever its capitals and spaces. A brand without a file gets the defaults."""
        return self._brands.get(_normal(name)) or Brand(name)


class _Allow(BaseModel):
    """The [allow] table."""

    model_config = ConfigDict(extra="forbid")

    online_payment: StrictBool = True
    address_change: StrictBool = True
    returns: StrictBool = Field(default=True, alias="return")


class _BrandFile(BaseModel):
    """What one file may hold. A name we don't know is a mistake."""

    model_config = ConfigDict(extra="forbid")

    brand: _Text
    languages: list[Language] = Field(default_factory=lambda: list(Language), min_length=1)
    allow: _Allow = Field(default_factory=_Allow)
    wording: _Wording = Field(default_factory=dict)

    @field_validator("languages")
    @classmethod
    def _no_repeats(cls, languages: list[Language]) -> list[Language]:
        if len(set(languages)) != len(languages):
            raise ValueError("a language is listed twice")
        return languages

    @field_validator("wording")
    @classmethod
    def _same_fields_as_ours(cls, wording: _Wording) -> _Wording:
        for language, sentences in wording.items():
            for key, sentence in sentences.items():
                where = f"{language.value}.{key.value}"
                if not sentence.strip():
                    raise ValueError(f"{where} is empty")
                ours = fields_of(language, key)
                if fields_of_own(sentence) != ours:
                    raise ValueError(f"{where} must have exactly these fields: {sorted(ours)}")
        return wording


def load_brands(folder: Path | None = None) -> Brands:
    """Read every brand file in the folder. BrandFileError names the file and the wrong part."""
    folder = folder or _DEFAULT_FOLDER
    if not folder.is_dir():
        raise BrandFileError(f"There is no folder of brand files at {folder}")
    brands: dict[str, Brand] = {}
    for path in sorted(folder.glob("*.toml")):
        brand = _load(path)
        if _normal(brand.name) in brands:
            raise BrandFileError(f"{path.name}: brand {brand.name!r} already has another file")
        brands[_normal(brand.name)] = brand
    return Brands(brands)


def _load(path: Path) -> Brand:
    try:
        parsed = _BrandFile.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValidationError as error:
        raise BrandFileError(f"{path.name}: {_wrong_parts(error)}") from error
    except ValueError as error:  # not TOML, or not UTF-8
        raise BrandFileError(f"{path.name}: {error}") from error
    allow = parsed.allow
    allowed = Allowed(allow.online_payment, allow.address_change, allow.returns)
    return Brand(parsed.brand, tuple(parsed.languages), allowed, parsed.wording)


def _wrong_parts(error: ValidationError) -> str:
    """Each wrong part with its value, which the person fixing the file needs. Brand files hold no secrets."""
    return "; ".join(
        f"{'.'.join(map(str, wrong['loc']))}: {wrong['msg']} (got {wrong['input']!r})" for wrong in error.errors()
    )


def _normal(name: str) -> str:
    return " ".join(name.split()).casefold()
