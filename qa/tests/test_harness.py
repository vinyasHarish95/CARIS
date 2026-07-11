from __future__ import annotations

import math

import pytest

from qa.harness import QaHarnessError, execute_case


@pytest.mark.parametrize(
	"timeout",
	[0, -1, math.nan, math.inf, -math.inf, True, "1"],
)
def test_execute_case_rejects_invalid_timeout_before_database(timeout) -> None:
	with pytest.raises(QaHarnessError, match="positive finite number"):
		execute_case("0" * 32, turn_timeout_seconds=timeout)
