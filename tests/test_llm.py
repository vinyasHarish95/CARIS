import hashlib
import json
from types import SimpleNamespace

import pytest

import backend.openai_client as openai_client_module
import backend.llm as llm_module
from backend.llm import (
	LLMOutputParseError,
	LLMResponseError,
	LLMStructuredResponse,
	decode_concatenated_json_objects,
	generate_structured_llm_response,
	hashed_safety_identifier,
	items_for_next_input,
	parse_strict_json_output,
	strip_json_fences,
)
from config import (
	RAG_INGESTION_LLM_MODEL,
	USER_FACING_LLM_MODEL,
	VOICE_CONTROL_LLM_MODEL,
	VOICE_RESPONSE_LLM_MODEL,
)


def _fake_response(
	*,
	output_text=None,
	output=None,
	usage=None,
	service_tier=None,
	**attrs,
):
	return SimpleNamespace(
		output_text=output_text,
		output=list(output or ()),
		usage=usage,
		service_tier=service_tier,
		**attrs,
	)


def _fake_message(*, role="assistant", phase=None, text=""):
	content_part = SimpleNamespace(type="output_text", text=text)
	return SimpleNamespace(type="message", role=role, phase=phase, content=[content_part])


def _fake_reasoning_item():
	# Reasoning items aren't messages; they should never end up in the
	# selected output text.
	return SimpleNamespace(type="reasoning", role=None, phase=None, content=None)


def _install_fake_client(monkeypatch, response):
	calls = []

	class FakeResponses:
		def create(self, **kwargs):
			calls.append(kwargs)
			return response

	class FakeOpenAI:
		responses = FakeResponses()

	monkeypatch.setattr(llm_module, "get_openai_client", lambda: FakeOpenAI())
	return calls


def _install_fake_streaming_client(monkeypatch, events, final_response):
	calls = []

	class FakeStream:
		def __enter__(self):
			return self

		def __exit__(self, exc_type, exc, traceback):
			return False

		def __iter__(self):
			return iter(events)

		def get_final_response(self):
			return final_response

	class FakeResponses:
		def stream(self, **kwargs):
			calls.append(kwargs)
			return FakeStream()

	class FakeOpenAI:
		responses = FakeResponses()

	monkeypatch.setattr(llm_module, "get_openai_client", lambda: FakeOpenAI())
	return calls


def test_generate_structured_llm_response_prefers_final_answer_phase(monkeypatch) -> None:
	response = _fake_response(
		output_text='{"type":"x"}{"type":"x"}',  # what the SDK would concatenate
		output=[
			_fake_reasoning_item(),
			_fake_message(phase="commentary", text='{"type":"x"}'),
			_fake_message(phase="final_answer", text='{"type":"x"}'),
		],
	)
	_install_fake_client(monkeypatch, response)

	result = generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert isinstance(result, LLMStructuredResponse)
	# Phase-aware path took only the final_answer message - no duplication.
	assert result.output_text == '{"type":"x"}'


def test_generate_structured_llm_response_streams_final_answer_deltas(
	monkeypatch,
) -> None:
	final_response = _fake_response(
		output_text='{"type":"response_to_user","content":"Hello."}',
		output=[
			_fake_message(
				phase="final_answer",
				text='{"type":"response_to_user","content":"Hello."}',
			)
		],
	)
	events = [
		SimpleNamespace(
			type="response.output_item.added",
			item=SimpleNamespace(id="msg_commentary", phase="commentary"),
		),
		SimpleNamespace(
			type="response.output_text.delta",
			item_id="msg_commentary",
			delta='{"type":"response_to_user","content":"Ignore."}',
		),
		SimpleNamespace(
			type="response.output_item.added",
			item=SimpleNamespace(id="msg_final", phase="final_answer"),
		),
		SimpleNamespace(
			type="response.output_text.delta",
			item_id="msg_final",
			delta='{"type":"response_to_user",',
		),
		SimpleNamespace(
			type="response.output_text.delta",
			item_id="msg_final",
			delta='"content":"Hello."}',
		),
	]
	calls = _install_fake_streaming_client(monkeypatch, events, final_response)
	deltas = []

	result = generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
		on_output_text_delta=deltas.append,
	)

	assert result.output_text == '{"type":"response_to_user","content":"Hello."}'
	assert deltas == ['{"type":"response_to_user",', '"content":"Hello."}']
	assert calls[0]["store"] is False


def test_generate_structured_llm_response_falls_back_to_output_text(monkeypatch) -> None:
	# No phase on the message item - older SDK / older model. Fall back.
	response = _fake_response(
		output_text='{"type":"y"}',
		output=[_fake_message(phase=None, text='{"type":"y"}')],
	)
	_install_fake_client(monkeypatch, response)

	result = generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert result.output_text == '{"type":"y"}'


def test_generate_structured_llm_response_extracts_usage_and_estimated_cost(
	monkeypatch,
) -> None:
	prompt_cache_key = (
		"caris-v1:user_facing:"
		+ hashlib.sha3_256(b"user_facing:t").hexdigest()[:16]
	)
	response = _fake_response(
		output_text='{"type":"z"}',
		id="resp_123",
		status="completed",
		incomplete_details=None,
		max_output_tokens=64,
		temperature=1.0,
		top_p=0.98,
		text={
			"format": {
				"type": "json_schema",
				"name": "t",
			},
			"verbosity": "medium",
		},
		reasoning={
			"context": "all_turns",
			"effort": "low",
		},
		service_tier="default",
		store=False,
		prompt_cache_key=prompt_cache_key,
		truncation="disabled",
		usage={
			"input_tokens": 100,
			"output_tokens": 20,
			"total_tokens": 120,
			"input_tokens_details": {
				"cached_tokens": 10,
				"cache_write_tokens": 20,
			},
			"output_tokens_details": {"reasoning_tokens": 5},
		},
	)
	_install_fake_client(monkeypatch, response)

	result = generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert result.usage is not None
	assert result.usage.tier == "user_facing"
	assert result.usage.model == USER_FACING_LLM_MODEL
	assert result.usage.schema_name == "t"
	assert result.usage.response_id == "resp_123"
	assert result.usage.response_status == "completed"
	assert result.usage.incomplete_details is None
	assert result.usage.reasoning_effort == "low"
	assert result.usage.reasoning_effort_actual == "low"
	assert result.usage.reasoning_context_actual == "all_turns"
	assert result.usage.max_output_tokens_requested == 64
	assert result.usage.max_output_tokens_actual == 64
	assert result.usage.temperature_requested is None
	assert result.usage.temperature_actual == 1.0
	assert result.usage.top_p_requested is None
	assert result.usage.top_p_actual == 0.98
	assert result.usage.text_verbosity_requested == "medium"
	assert result.usage.text_verbosity_actual == "medium"
	assert result.usage.text_format_type_requested == "json_schema"
	assert result.usage.text_format_type_actual == "json_schema"
	assert result.usage.truncation_actual == "disabled"
	assert result.usage.store_requested is False
	assert result.usage.store_actual is False
	assert result.usage.prompt_cache_key_requested == prompt_cache_key
	assert result.usage.prompt_cache_key_actual == prompt_cache_key
	assert result.usage.input_tokens == 100
	assert result.usage.cached_input_tokens == 10
	assert result.usage.cache_write_input_tokens == 20
	assert result.usage.output_tokens == 20
	assert result.usage.total_tokens == 120
	assert result.usage.output_token_details == {"reasoning_tokens": 5}
	assert result.usage.estimated_cost_usd == pytest.approx(0.00108)
	assert result.usage.service_tier_cost_multiplier == 1.0
	assert result.usage.as_details()["reasoning_effort"] == "low"
	assert result.usage.as_details()["temperature_requested"] is None
	assert result.usage.as_details()["temperature_actual"] == 1.0
	assert result.usage.as_details()["top_p_actual"] == 0.98
	assert result.usage.service_tier_requested == "default"
	assert result.usage.service_tier_actual == "default"
	assert result.usage.as_details()["service_tier_cost_multiplier"] == 1.0
	assert result.usage.as_details()["service_tier_requested"] == "default"
	assert result.usage.as_details()["service_tier_actual"] == "default"
	assert result.usage.as_details()["prompt_cache_key_requested"] == prompt_cache_key
	assert result.usage.as_details()["prompt_cache_key_actual"] == prompt_cache_key


def test_generate_structured_llm_response_preserves_zero_usage_fields(
	monkeypatch,
) -> None:
	response = _fake_response(
		output_text='{"type":"z"}',
		usage={
			"input_tokens": 0,
			"prompt_tokens": 999,
			"output_tokens": 0,
			"completion_tokens": 999,
			"total_tokens": 0,
			"input_tokens_details": {
				"cached_tokens": 0,
				"cached_input_tokens": 999,
				"cache_write_tokens": 0,
				"cache_write_input_tokens": 999,
			},
		},
	)
	_install_fake_client(monkeypatch, response)

	result = generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert result.usage is not None
	assert result.usage.input_tokens == 0
	assert result.usage.cached_input_tokens == 0
	assert result.usage.cache_write_input_tokens == 0
	assert result.usage.output_tokens == 0
	assert result.usage.total_tokens == 0
	assert result.usage.estimated_cost_usd == 0.0


def test_pricing_for_model_prefers_exact_then_longest_prefix(monkeypatch) -> None:
	from values import OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS

	assert llm_module._pricing_for_model("gpt-5.6-sol") is (
		OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS["gpt-5.6-sol"]
	)
	assert llm_module._pricing_for_model("gpt-5.6-terra") is (
		OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS["gpt-5.6-terra"]
	)
	assert llm_module._pricing_for_model("gpt-5.6-luna") is (
		OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS["gpt-5.6-luna"]
	)

	base_pricing = {"input": 2.0, "cached_input": 0.2, "output": 12.0}
	small_pricing = {"input": 1.0, "cached_input": 0.1, "output": 6.0}
	monkeypatch.setattr(
		llm_module,
		"OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS",
		{
			"example-model": base_pricing,
			"example-model-small": small_pricing,
		},
	)
	# Nested historical families must use the longest prefix, not insertion order.
	assert llm_module._pricing_for_model("example-model-small-2026-07-17") is (
		small_pricing
	)
	assert llm_module._pricing_for_model("example-model-2026-07-17") is base_pricing
	# Prefix matches require a "-" boundary; unrelated models stay unpriced.
	assert llm_module._pricing_for_model("example-modelish-preview") is None
	assert llm_module._pricing_for_model("unknown-model") is None


def test_generate_structured_llm_response_raises_when_no_output(monkeypatch) -> None:
	response = _fake_response(output_text=None, output=[])
	_install_fake_client(monkeypatch, response)

	with pytest.raises(LLMResponseError):
		generate_structured_llm_response(
			tier="user_facing",
			instructions="sys",
			input="hi",
			schema={"type": "object"},
			schema_name="t",
			max_output_tokens=64,
		)


def test_generate_structured_llm_response_logs_api_errors_without_plaintext(
	monkeypatch,
) -> None:
	user_specific_text = "patient says their private recovery note"
	body = f'{{"error":"invalid request near {user_specific_text}"}}'
	logs = []

	def fake_try_write_rag_log(level, event, details=None, **kwargs):
		logs.append(
			{
				"level": level,
				"event": event,
				"details": details,
				"source": kwargs.get("source"),
			}
		)
		return "a" * 64

	class FakeOpenAIError(Exception):
		pass

	class FakeResponses:
		def create(self, **kwargs):
			exc = FakeOpenAIError(f"request failed for {user_specific_text}")
			exc.body = body
			raise exc

	class FakeOpenAI:
		responses = FakeResponses()

	monkeypatch.setattr(llm_module, "get_openai_client", lambda: FakeOpenAI())
	monkeypatch.setattr(
		"backend.rag.logs.try_write_rag_log",
		fake_try_write_rag_log,
	)

	with pytest.raises(FakeOpenAIError):
		generate_structured_llm_response(
			tier="user_facing",
			instructions="sys",
			input="hi",
			schema={"type": "object"},
			schema_name="t",
			max_output_tokens=64,
		)

	assert len(logs) == 1
	assert logs[0]["level"] == "ERROR"
	assert logs[0]["event"] == "llm.api_call.failed"
	assert logs[0]["source"] == "backend.llm"
	details = logs[0]["details"]
	assert details["exception_type"] == "FakeOpenAIError"
	assert details["provider_error_body"] == {
		"mode": "sha3_256",
		"sha3_256": hashlib.sha3_256(body.encode("utf-8")).hexdigest(),
		"chars": len(body),
	}
	message = f"request failed for {user_specific_text}"
	assert details["exception_message"] == {
		"mode": "sha3_256",
		"sha3_256": hashlib.sha3_256(message.encode("utf-8")).hexdigest(),
		"chars": len(message),
	}
	serialized_details = json.dumps(details)
	assert user_specific_text not in serialized_details
	assert "body" not in details


def test_items_for_next_input_round_trips_reasoning_with_required_shape() -> None:
	# Per OpenAI docs: reasoning items must be passed back with `type`, `id`,
	# `summary`, `encrypted_content` intact; `id` is REQUIRED.
	# Assistant messages must round-trip with `phase` preserved (dropping
	# `phase` degrades reasoning-model performance per the prompt-guidance docs).
	# Both commentary and final_answer messages are sent back; only `id` and
	# `status` are stripped.
	response = LLMStructuredResponse(
		output_text='{"type":"response_to_user"}',
		output_items=[
			{
				"id": "rs_abc",
				"type": "reasoning",
				"summary": [{"type": "summary_text", "text": "plan"}],
				"encrypted_content": "encrypted-blob",
				"status": "completed",
			},
			{
				"id": "msg_commentary",
				"type": "message",
				"role": "assistant",
				"status": "completed",
				"phase": "commentary",
				"content": [{"type": "output_text", "text": "thinking out loud"}],
			},
			{
				"id": "msg_final",
				"type": "message",
				"role": "assistant",
				"status": "completed",
				"phase": "final_answer",
				"content": [{"type": "output_text", "text": '{"type":"response_to_user"}'}],
			},
		],
	)

	replay = items_for_next_input(response)

	assert replay == [
		{
			"type": "reasoning",
			"id": "rs_abc",
			"summary": [{"type": "summary_text", "text": "plan"}],
			"encrypted_content": "encrypted-blob",
		},
		{
			"role": "assistant",
			"content": "thinking out loud",
			"phase": "commentary",
		},
		{
			"role": "assistant",
			"content": '{"type":"response_to_user"}',
			"phase": "final_answer",
		},
	]


def test_items_for_next_input_skips_reasoning_without_id() -> None:
	# A reasoning item without an id is not a valid input item; skip it
	# rather than emit something the API will reject. Fall back to the
	# single-message form using output_text.
	response = LLMStructuredResponse(
		output_text='{"type":"x"}',
		output_items=[
			{"type": "reasoning", "summary": [], "encrypted_content": "blob"},
		],
	)
	assert items_for_next_input(response) == [
		{"role": "assistant", "content": '{"type":"x"}'},
	]


def test_items_for_next_input_skips_reasoning_without_encrypted_content() -> None:
	response = LLMStructuredResponse(
		output_text='{"type":"x"}',
		output_items=[
			{"type": "reasoning", "id": "rs_missing", "summary": []},
			{
				"type": "message",
				"role": "assistant",
				"content": [{"type": "output_text", "text": '{"type":"x"}'}],
			},
		],
	)

	assert items_for_next_input(response) == [
		{"role": "assistant", "content": '{"type":"x"}'},
	]


def test_items_for_next_input_handles_message_without_phase() -> None:
	# Older models may not emit phase. We pass the message through without
	# the phase key in that case (don't synthesize a value).
	response = LLMStructuredResponse(
		output_text='{"type":"x"}',
		output_items=[
			{
				"id": "msg_xyz",
				"type": "message",
				"role": "assistant",
				"status": "completed",
				"content": [{"type": "output_text", "text": '{"type":"x"}'}],
			},
		],
	)
	assert items_for_next_input(response) == [
		{"role": "assistant", "content": '{"type":"x"}'},
	]


def test_items_for_next_input_returns_empty_when_no_output_text() -> None:
	response = LLMStructuredResponse(output_text="", output_items=[])
	assert items_for_next_input(response) == []


def test_user_facing_tier_requests_encrypted_reasoning(monkeypatch) -> None:
	response = _fake_response(output_text='{"type":"z"}')
	calls = _install_fake_client(monkeypatch, response)

	generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert calls[0].get("include") == ["reasoning.encrypted_content"]
	assert calls[0]["reasoning"] == {"effort": "low", "context": "all_turns"}
	assert "temperature" not in calls[0]
	assert calls[0]["service_tier"] == "default"


def test_safety_identifier_is_hashed_and_forwarded(monkeypatch) -> None:
	response = _fake_response(output_text='{"type":"z"}')
	calls = _install_fake_client(monkeypatch, response)
	safety_identifier = hashed_safety_identifier("user", "user-123")

	generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
		safety_identifier=safety_identifier,
	)

	assert safety_identifier == hashlib.sha3_256(b"user:user-123").hexdigest()
	assert calls[0]["safety_identifier"] == safety_identifier
	assert "user-123" not in safety_identifier


def test_safety_identifier_rejects_values_over_api_limit(monkeypatch) -> None:
	monkeypatch.setattr(
		"backend.llm.get_openai_client",
		lambda: pytest.fail("invalid input must fail before creating a client"),
	)

	with pytest.raises(ValueError, match="at most 64 characters"):
		generate_structured_llm_response(
			tier="user_facing",
			instructions="sys",
			input="hi",
			schema={"type": "object"},
			schema_name="t",
			max_output_tokens=64,
			safety_identifier="x" * 65,
		)


@pytest.mark.parametrize(
	("tier", "model"),
	(
		("rag_ingestion", RAG_INGESTION_LLM_MODEL),
		("user_facing", USER_FACING_LLM_MODEL),
		("voice_control", VOICE_CONTROL_LLM_MODEL),
		("voice_response", VOICE_RESPONSE_LLM_MODEL),
	),
)
def test_product_llm_tiers_use_only_low_or_no_reasoning_and_default_service_tier(
	monkeypatch,
	tier,
	model,
) -> None:
	response = _fake_response(output_text='{"type":"z"}')
	calls = _install_fake_client(monkeypatch, response)

	generate_structured_llm_response(
		tier=tier,
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert model == USER_FACING_LLM_MODEL
	assert calls[0]["model"] == USER_FACING_LLM_MODEL
	assert calls[0]["service_tier"] == "default"
	assert calls[0]["prompt_cache_key"].startswith(f"caris-v1:{tier}:")
	assert len(calls[0]["prompt_cache_key"]) <= 64
	if tier == "rag_ingestion":
		assert calls[0]["reasoning"] == {"effort": "low"}
	elif tier == "user_facing":
		assert calls[0]["reasoning"] == {
			"effort": "low",
			"context": "all_turns",
		}
	else:
		assert calls[0]["reasoning"] == {"effort": "none"}


def test_user_facing_tier_ignores_legacy_service_tier_env(monkeypatch) -> None:
	response = _fake_response(
		output_text='{"type":"z"}',
		service_tier="default",
		usage={
			"input_tokens": 1,
			"output_tokens": 2,
			"total_tokens": 3,
		},
	)
	calls = _install_fake_client(monkeypatch, response)
	monkeypatch.setenv("CARIS_OPENAI_SERVICE_TIER", "priority")

	result = generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert calls[0]["service_tier"] == "default"
	assert result.usage is not None
	assert result.usage.service_tier_requested == "default"
	assert result.usage.service_tier_actual == "default"
	assert result.usage.service_tier_cost_multiplier == 1.0
	assert result.usage.estimated_cost_usd == pytest.approx(0.000065)


def test_temperature_is_omitted_when_reasoning_is_enabled(monkeypatch) -> None:
	response = _fake_response(output_text='{"type":"z"}')
	calls = _install_fake_client(monkeypatch, response)
	monkeypatch.setitem(
		llm_module._TIER_CONFIGS,
		"user_facing",
		llm_module._LLMTierConfig(
			model="gpt-4.1",
			reasoning_effort="low",
			include_encrypted_reasoning=False,
		),
	)

	generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert "temperature" not in calls[0]


def test_temperature_is_sent_when_reasoning_is_none(monkeypatch) -> None:
	response = _fake_response(output_text='{"type":"z"}')
	calls = _install_fake_client(monkeypatch, response)
	monkeypatch.setitem(
		llm_module._TIER_CONFIGS,
		"user_facing",
		llm_module._LLMTierConfig(
			model="example-reasoning-model",
			reasoning_effort="none",
			include_encrypted_reasoning=False,
		),
	)

	generate_structured_llm_response(
		tier="user_facing",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert calls[0]["temperature"] == 0.0


def test_strip_json_fences_handles_no_fence_and_single_and_multi() -> None:
	assert strip_json_fences('{"a":1}') == '{"a":1}'
	assert strip_json_fences('```json\n{"a":1}\n```') == '{"a":1}'
	assert strip_json_fences(
		'```{"a":1}``````json{"a":1}```'
	) == '{"a":1}{"a":1}'


def test_decode_concatenated_json_objects_returns_each_object() -> None:
	assert decode_concatenated_json_objects('{"a":1}  {"a":1}') == [
		{"a": 1},
		{"a": 1},
	]
	assert decode_concatenated_json_objects("") == []
	assert decode_concatenated_json_objects("not json") is None


def test_parse_strict_json_output_accepts_duplicates_rejects_distinct() -> None:
	# Byte-identical duplicates are silently collapsed.
	obj = parse_strict_json_output('{"type":"x"}{"type":"x"}', context="t")
	assert obj == {"type": "x"}

	# Distinct objects fail.
	with pytest.raises(LLMOutputParseError, match="multiple distinct"):
		parse_strict_json_output('{"type":"x"}{"type":"y"}', context="t")

	# Invalid JSON fails.
	with pytest.raises(LLMOutputParseError, match="not valid JSON"):
		parse_strict_json_output("not json", context="t")

	# Empty after fence strip fails.
	with pytest.raises(LLMOutputParseError, match="empty"):
		parse_strict_json_output("```\n```", context="t")

	# JSON literal that isn't an object (e.g. an array) fails.
	with pytest.raises(LLMOutputParseError, match="must be an object"):
		parse_strict_json_output("[1,2,3]", context="t")


def test_parse_strict_json_output_preserves_markdown_fences_inside_strings() -> None:
	obj = parse_strict_json_output(
		'{"type":"response_to_user","content":"```text\\nhello\\n```"}',
		context="t",
	)

	assert obj == {
		"type": "response_to_user",
		"content": "```text\nhello\n```",
	}


def test_rag_ingestion_tier_does_not_request_encrypted_reasoning(monkeypatch) -> None:
	response = _fake_response(
		output_text='{"type":"z"}',
		max_output_tokens=64,
		temperature=1.0,
		top_p=0.98,
		reasoning={"effort": "low", "context": "current_turn"},
		usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
	)
	calls = _install_fake_client(monkeypatch, response)
	monkeypatch.setenv("CARIS_OPENAI_SERVICE_TIER", "priority")

	result = generate_structured_llm_response(
		tier="rag_ingestion",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert "include" not in calls[0]
	assert "temperature" not in calls[0]
	assert calls[0]["service_tier"] == "default"
	assert result.usage is not None
	assert result.usage.temperature_requested is None
	assert result.usage.temperature_actual == 1.0
	assert result.usage.top_p_requested is None
	assert result.usage.top_p_actual == 0.98
	assert result.usage.reasoning_effort == "low"
	assert result.usage.reasoning_effort_actual == "low"


def test_generate_structured_llm_response_rag_ingestion_uses_sol_low_and_default(
	monkeypatch,
) -> None:
	response = _fake_response(output_text='{"type":"z"}')
	calls = _install_fake_client(monkeypatch, response)

	generate_structured_llm_response(
		tier="rag_ingestion",
		instructions="sys",
		input="hi",
		schema={"type": "object"},
		schema_name="t",
		max_output_tokens=64,
	)

	assert calls[0]["model"] == RAG_INGESTION_LLM_MODEL
	assert calls[0]["reasoning"] == {"effort": "low"}
	assert calls[0]["service_tier"] == "default"


def test_openai_client_uses_configured_timeout_and_retries(monkeypatch) -> None:
	calls = []

	class FakeOpenAI:
		def __init__(self, **kwargs):
			calls.append(kwargs)

	monkeypatch.setenv("CARIS_OPENAI_TIMEOUT_SECONDS", "45.5")
	monkeypatch.setenv("CARIS_OPENAI_MAX_RETRIES", "0")
	monkeypatch.setattr(openai_client_module, "OpenAI", FakeOpenAI)
	monkeypatch.setattr(openai_client_module, "_client", None)

	client = openai_client_module.get_openai_client()

	assert isinstance(client, FakeOpenAI)
	assert calls == [{"timeout": 45.5, "max_retries": 0}]


def test_openai_client_uses_generous_finite_defaults(monkeypatch) -> None:
	calls = []

	class FakeOpenAI:
		def __init__(self, **kwargs):
			calls.append(kwargs)

	monkeypatch.delenv("CARIS_OPENAI_TIMEOUT_SECONDS", raising=False)
	monkeypatch.delenv("CARIS_OPENAI_MAX_RETRIES", raising=False)
	monkeypatch.setattr(openai_client_module, "OpenAI", FakeOpenAI)
	monkeypatch.setattr(openai_client_module, "_client", None)

	client = openai_client_module.get_openai_client()

	assert isinstance(client, FakeOpenAI)
	assert calls == [{"timeout": 300.0, "max_retries": 1}]


def test_openai_client_rejects_nonfinite_timeout(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_OPENAI_TIMEOUT_SECONDS", "nan")
	monkeypatch.setattr(openai_client_module, "_client", None)

	with pytest.raises(ValueError, match="finite number"):
		openai_client_module.get_openai_client()


@pytest.mark.parametrize("raw_value", ["-1", "1.5", "many"])
def test_openai_client_rejects_invalid_max_retries(monkeypatch, raw_value) -> None:
	monkeypatch.setenv("CARIS_OPENAI_MAX_RETRIES", raw_value)
	monkeypatch.setattr(openai_client_module, "_client", None)

	with pytest.raises(ValueError, match="CARIS_OPENAI_MAX_RETRIES"):
		openai_client_module.get_openai_client()
