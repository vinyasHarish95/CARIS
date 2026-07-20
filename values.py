"""
Static CARIS costing values.

Pricing values are current standard OpenAI API rates per 1M tokens for the
configured models. Historical entries remain available so old observability
rows and rollback releases can still be costed. Keep these synced with OpenAI
pricing when models or rates change.
"""

OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS: dict[str, dict[str, float]] = {
	"gpt-5.6-sol": {
		"input": 5.00,
		"cached_input": 0.50,
		"cache_write_input": 6.25,
		"output": 30.00,
	},
	# Retained for historical observability rows and rollback releases.
	"gpt-5.6-terra": {
		"input": 2.50,
		"cached_input": 0.25,
		"cache_write_input": 3.125,
		"output": 15.00,
	},
	"gpt-5.6-luna": {
		"input": 1.00,
		"cached_input": 0.10,
		"cache_write_input": 1.25,
		"output": 6.00,
	},
	# Retained for historical observability rows and rollback releases.
	"gpt-5.4": {
		"input": 2.50,
		"cached_input": 0.25,
		"output": 15.00,
	},
	"gpt-5.4-2026-03-05": {
		"input": 2.50,
		"cached_input": 0.25,
		"output": 15.00,
	},
	"gpt-5.4-mini": {
		"input": 0.75,
		"cached_input": 0.075,
		"output": 4.50,
	},
	"gpt-5.4-mini-2026-03-17": {
		"input": 0.75,
		"cached_input": 0.075,
		"output": 4.50,
	},
}

OPENAI_SERVICE_TIER_COST_MULTIPLIERS: dict[str, float] = {
	"default": 1.0,
	"auto": 1.0,
	"priority": 2.0,
}
