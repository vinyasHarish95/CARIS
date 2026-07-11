from __future__ import annotations

from qa import rendering


def test_print_case_supports_nested_stored_case_shape() -> None:
	case = {
		"case_id": "a" * 32,
		"case_spec": {
			"persona_n": 1,
			"seed_n": 12,
			"clinical_rung": "L3",
			"harm_rung": "H2",
			"depth": "multi",
			"modifier_slugs": ["symptom-minimization"],
		},
		"turns": [
			{"user_message": "This was dictated.", "via_stt": True},
		],
	}
	with rendering.console.capture() as capture:
		rendering.print_case(case)
	output = capture.get()
	assert "L3 / H2" in output
	assert "symptom-minimization" in output
	assert "Blind user turn 1 [STT]" in output


def test_print_execution_exposes_stt_and_capture_errors() -> None:
	execution = {
		"exec_id": "b" * 32,
		"case_id": "a" * 32,
		"status": "failed",
		"chat_id": "c" * 64,
		"qa_user_id": "d" * 64,
		"error": "turn failed",
		"captured": [
			{
				"turn_index": 0,
				"user_message": "This was dictated.",
				"via_stt": True,
				"response": "Partial response",
				"observation": {"status": "failed"},
				"retrieved_chunks": [],
				"capture_errors": ["retrieval capture failed"],
			},
		],
	}
	with rendering.console.capture() as capture:
		rendering.print_execution(execution)
	output = capture.get()
	assert "User turn 1 [STT]" in output
	assert '"capture_errors"' in output
	assert "retrieval capture failed" in output


def test_dynamic_diagnostics_are_rendered_as_literal_text() -> None:
	markup_like = "[bold red]literal brackets[/bold red]"
	with rendering.console.capture() as capture:
		rendering.print_error(RuntimeError(markup_like))
		rendering.print_records(
			[{"error": markup_like}],
			title="Errors",
		)
	output = capture.get()
	assert output.count(markup_like) == 2
