from labviz_api.result_difference import Fact, ResultFacts, difference


def facts(value: float) -> ResultFacts:
    return ResultFacts(facts=[Fact(kind="summary", name="mean_sd", value=value)], total=1)


def test_rounding_is_no_change_and_a_small_change_is() -> None:
    def change(before: float, after: float) -> float:
        return float(difference(facts(before), facts(after))["rows"][0]["change"])

    assert change(0.1 + 0.2, 0.3) == 0
    assert change(1.0, 1.0 + 1e-9) > 0
    assert change(0.0, 1e-15) == 1e-15
