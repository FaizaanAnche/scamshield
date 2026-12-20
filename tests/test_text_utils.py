from scamshield.text_utils import handcrafted_features, normalize_text, obfuscation_count, FEATURE_NAMES


def test_leetspeak_and_symbols_are_undone():
    assert normalize_text("FR33 G1FT") == "free gift"
    assert "update" in normalize_text("kyc-updat3 karo")


def test_spaced_and_dotted_letters_are_joined():
    assert "kyc" in normalize_text("k.y.c update")
    assert "free" in normalize_text("f r e e offer")


def test_lookalike_unicode_letters_are_mapped():
    assert normalize_text("\u0430ccount bl\u043eck") == "account block"


def test_masking_of_urls_phones_money_numbers():
    out = normalize_text("Call 98765 43210 or open bit.ly/abc123 to claim Rs 5,000. OTP 482913")
    assert "<phone>" in out and "<url>" in out and "<money>" in out and "<num>" in out
    assert "98765" not in out and "bit.ly" not in out


def test_times_and_units_are_not_leetified():
    assert "10am" in normalize_text("Meeting at 10am")
    assert "5pm" in normalize_text("see you 5pm")


def test_repeated_characters_collapse():
    assert normalize_text("freeeeee offer") == "freee offer".replace("freee", "free") or "freee" not in normalize_text("freeeeee")


def test_obfuscation_count():
    assert obfuscation_count("Your account will be blocked today") == 0
    assert obfuscation_count("Fr33 g1ft cl1ck h3re") >= 3


def test_handcrafted_feature_vector_shape():
    f = handcrafted_features("URGENT!! Click http://x.in now")
    assert len(f) == len(FEATURE_NAMES)
    assert f[FEATURE_NAMES.index("url_count")] == 1
