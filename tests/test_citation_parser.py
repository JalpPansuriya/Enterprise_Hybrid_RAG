from app.generation.verifier import parse_claim_citations


def test_parse_claim_citations_extracts_claim_source_pairs() -> None:
    claims = parse_claim_citations("NBFCs have four layers [S1]. Base Layer includes NBFC-P2P [S2][S3].")

    assert [(claim.claim, claim.source_id) for claim in claims] == [
        ("NBFCs have four layers", "S1"),
        ("Base Layer includes NBFC-P2P", "S2"),
        ("Base Layer includes NBFC-P2P", "S3"),
    ]


def test_parse_claim_citations_keeps_markdown_bullets_separate() -> None:
    claims = parse_claim_citations(
        "The Base Layer includes:\n"
        "* Non-deposit taking NBFCs below ₹1,000 crore [S1].\n"
        "* NBFC-P2P and NBFC-AA [S2]."
    )

    assert [(claim.claim, claim.source_id) for claim in claims] == [
        ("Non-deposit taking NBFCs below ₹1,000 crore", "S1"),
        ("NBFC-P2P and NBFC-AA", "S2"),
    ]
