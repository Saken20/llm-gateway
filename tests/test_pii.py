import pytest

from llmgw.pii import RegexPIIFilter, iin_ok, luhn_ok
from llmgw.types import ChatCompletionRequest, ChatMessage

VALID_IIN = "900101300007"


@pytest.mark.parametrize("iin", [VALID_IIN, "851205401236", "010203500771"])
def test_iin_valid(iin: str) -> None:
    assert iin_ok(iin)


@pytest.mark.parametrize(
    "iin", ["900101300008", "901301300007", "900100300007", "12345", "90010130000a"]
)
def test_iin_invalid(iin: str) -> None:
    assert not iin_ok(iin)


def test_luhn() -> None:
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")


@pytest.mark.parametrize(
    ("text", "kind", "placeholder"),
    [
        (f"Менің ЖСН {VALID_IIN}, тексеріңіз", "iin", "[IIN]"),
        ("Позвоните мне: +7 701 123 45 67", "phone", "[PHONE]"),
        ("call 8(777)1234567 please", "phone", "[PHONE]"),
        ("пишите на aigerim.n@example.kz", "email", "[EMAIL]"),
        ("card 4111 1111 1111 1111 charged twice", "card", "[CARD]"),
    ],
)
def test_detect_and_mask(pii: RegexPIIFilter, text: str, kind: str, placeholder: str) -> None:
    r = pii.scan(text)
    assert kind in r.kinds
    assert placeholder in r.masked


def test_invalid_numbers_not_masked(pii: RegexPIIFilter) -> None:
    r = pii.scan("order 900101300008 and card 4111 1111 1111 1112")
    assert not r.has_pii
    assert r.masked == "order 900101300008 and card 4111 1111 1111 1112"


def test_sensitive_terms_flag_without_masking(pii: RegexPIIFilter) -> None:
    for text in ("Это конфиденциально", "құпия ақпарат", "my Passport expired"):
        r = pii.scan(text)
        assert r.kinds == {"sensitive_term"}
        assert r.masked == text


def test_no_terms_configured() -> None:
    assert not RegexPIIFilter(sensitive_terms=[]).scan("confidential").has_pii


def test_clean_text(pii: RegexPIIFilter) -> None:
    r = pii.scan("What is the capital of Kazakhstan? Астана.")
    assert not r.has_pii


def test_mask_request_handles_str_and_parts(pii: RegexPIIFilter) -> None:
    req = ChatCompletionRequest(
        model="auto",
        messages=[
            ChatMessage(role="system", content="be brief"),
            ChatMessage(role="user", content=f"IIN {VALID_IIN}"),
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "mail a@b.kz"},
                    {"type": "image_url", "image_url": {"url": "x"}},
                ],
            ),
        ],
    )
    masked, r = pii.mask_request(req)
    assert r.kinds == {"iin", "email"}
    assert masked.messages[1].content == "IIN [IIN]"
    parts = masked.messages[2].content
    assert isinstance(parts, list)
    assert parts[0]["text"] == "mail [EMAIL]"
    assert parts[1]["type"] == "image_url"
    assert req.messages[1].content == f"IIN {VALID_IIN}"  # original untouched
