from app.query_router import route_query


def test_route_query_handles_greetings() -> None:
    routed = route_query("Hello!")

    assert routed is not None
    assert routed.route == "small_talk"
    assert "RBI/NBFC" in routed.answer


def test_route_query_defaults_real_questions_to_pipeline() -> None:
    assert route_query("What are the NBFC Base Layer requirements?") is None
