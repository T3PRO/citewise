import pytest

from citewise.chunking import Passage
from citewise.verify import Claim, check, locate

PASSAGE = Passage(
    "loans.md",
    "Loans",
    "Adult members may borrow up to 20 items at a time.\n"
    "Visitors may read in the building but may not borrow items.\n"
    "A fine is at most 1,500 per year.",
    "lines 1-3",
)
QUOTE = "Adult members may borrow up to 20 items at a time."


def verdict(text: str, quote: str = QUOTE, source: int = 1):  # type: ignore[no-untyped-def]
    return check(Claim(text, source, quote), [PASSAGE])


def test_supported_claim_passes() -> None:
    assert verdict("Adult members can borrow 20 items.").supported


@pytest.mark.parametrize(
    ("text", "quote", "source", "reason"),
    [
        ("Adult members may borrow 25 items.", QUOTE, 1, "number not in the quoted text: 25"),
        ("Adult members may not borrow 20 items.", QUOTE, 1, "negation"),
        ("Visitors may borrow items.", "may not borrow items", 1, "negation"),
        ("Members may borrow 20 items.", "Members get unlimited loans.", 1, "not in the cited"),
        ("Members may borrow 20 items.", QUOTE, 2, "was not provided"),
        ("Members may borrow 20 items.", QUOTE, 0, "was not provided"),
        ("Laptops ship worldwide with insurance.", QUOTE, 1, "words not in the source"),
        ("  ", QUOTE, 1, "empty claim"),
        ("Members may borrow 20 items.", "", 1, "not in the cited"),
    ],
)
def test_unsupported_claims_are_blocked(text: str, quote: str, source: int, reason: str) -> None:
    result = verdict(text, quote, source)
    assert not result.supported
    assert reason in result.reason


def test_number_from_the_question_needs_a_number_from_the_source() -> None:
    question = "Can a 12 year old borrow 30 items?"
    good = Claim("An adult member may borrow 20 items, not a 12 year old.", 1, QUOTE)
    assert "negation" in check(good, [PASSAGE], question).reason
    repeats = Claim("Adult members may borrow 30 items.", 1, QUOTE)
    assert "30" in check(repeats, [PASSAGE], question).reason
    explains = Claim("Adult members may borrow 20 items, so 30 items is over the limit.", 1, QUOTE)
    assert check(explains, [PASSAGE], question).supported


@pytest.mark.parametrize(
    ("text", "supported"),
    [
        ("PVC may not go in the cutter.", True),
        ("PVC is banned from the cutter.", True),
        ("PVC is allowed in the cutter.", False),
    ],
)
def test_forbidden_means_not_allowed(text: str, supported: bool) -> None:
    passage = Passage("m.md", "Cutter", "PVC is forbidden in the cutter.", "lines 1-1")
    assert check(Claim(text, 1, passage.text), [passage]).supported == supported


def test_number_formats_are_equal() -> None:
    assert verdict(
        "A fine is at most 1500 per year.", "A fine is at most 1,500 per year."
    ).supported


def test_near_quote_is_replaced_by_the_real_sentence() -> None:
    assert locate("Adult members can borrow up to 20 items at a time", PASSAGE.text) == QUOTE


def test_dropping_not_from_the_quote_does_not_help() -> None:
    altered = "Visitors may read in the building but may borrow items."
    result = verdict("Visitors may read in the building and may borrow items.", altered)
    assert not result.supported
    assert "negation" in result.reason
    assert "may not borrow" in result.quote


def test_made_up_quote_is_not_located() -> None:
    assert locate("Everyone may borrow as much as they like", PASSAGE.text) is None
