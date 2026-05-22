"""
Static CARIS cosing values.

Pricing values are current standard OpenAI API rates per 1M tokens for the
pinned models. Keep these synced with OpenAI pricing when models or rates
change.
"""

OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS: dict[str, dict[str, float]] = {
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
	"gpt-5.4-nano": {
		"input": 0.20,
		"cached_input": 0.02,
		"output": 1.25,
	},
	"gpt-5.4-nano-2026-03-17": {
		"input": 0.20,
		"cached_input": 0.02,
		"output": 1.25,
	},
}
