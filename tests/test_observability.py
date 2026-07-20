import json
from pathlib import Path

import pytest
from psycopg import sql

import backend.simple_chat as simple_chat_module
from backend.admin_dashboard import (
	ALL_ESCALATION_TYPES,
	EffectiveEscalationFilters,
	load_admin_dashboard,
	load_admin_turn_detail,
	load_escalation_queue,
	resolve_admin_time_window,
	update_escalation_group_review,
)
from backend.auth import create_user
from backend.llm import LLMStructuredResponse, LLMUsage
from backend.observability import TurnObservationBuilder, write_chat_turn_observation
from backend.rag import (
	ObservabilityTableNames,
	RAG_LOG_USER_INPUTS_PLAINTEXT_ENV,
	RagTableNames,
	RetrievedChunk,
	RetrievedDocument,
	RetrievedDocumentChunk,
	connect_rag,
	drop_observability_schema,
	drop_rag_schema,
	hash_text,
	initialize_observability_schema,
)
from backend.rag.pdf_assets import PdfChunkPageSource, PdfImageAsset, PdfRenderedPage
from backend.simple_chat import SimpleChatService, SimpleChatToolDispatcher
from config import USER_FACING_LLM_MODEL
from version import CARIS_VERSION


TEST_TABLES = RagTableNames(
	documents="test_obs_rag_documents",
	document_chunks="test_obs_rag_document_chunks",
	document_chunk_embeddings="test_obs_rag_document_chunk_embeddings",
	pdf_visual_assets="test_obs_pdf_visual_assets",
	rag_logs="test_obs_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_obs_users",
	user_profiles="test_obs_user_profiles",
	user_emails="test_obs_user_emails",
	user_onboarding="test_obs_user_onboarding",
	fast_track_users="test_obs_fast_track_users",
	user_data_consents="test_obs_user_data_consents",
	user_phone_numbers="test_obs_user_phone_numbers",
	phone_number_link_attempts="test_obs_phone_number_link_attempts",
	user_global_memories="test_obs_user_global_memories",
	user_personal_memories="test_obs_user_personal_memories",
	simple_chats="test_obs_simple_chats",
	simple_chat_titles="test_obs_simple_chat_titles",
	simple_chat_summaries="test_obs_simple_chat_summaries",
	simple_chat_visible_messages="test_obs_simple_chat_visible_messages",
	chat_turn_observations="test_obs_chat_turn_observations",
	chat_tool_call_observations="test_obs_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_obs_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_obs_chat_rag_retrieval_chunks",
	chat_turn_citations="test_obs_chat_turn_citations",
	chat_response_claims="test_obs_chat_response_claims",
	chat_response_claim_citations="test_obs_chat_response_claim_citations",
	chat_turn_notes="test_obs_chat_turn_notes",
	chat_turn_evaluations="test_obs_chat_turn_evaluations",
	chat_turn_themes="test_obs_chat_turn_themes",
	chat_turn_escalations="test_obs_chat_turn_escalations",
	voice_call_sessions="test_obs_voice_call_sessions",
	voice_call_turns="test_obs_voice_call_turns",
	admin_dashboard_preferences="test_obs_admin_dashboard_preferences",
)

DOC_ID = "b" * 64
CHUNK_ID = "a" * 64
IMAGE_ID = "pdfimg_" + CHUNK_ID + "_0"


def test_turn_evaluation_supports_na_source_agreement_and_confidence_reason() -> None:
	builder = TurnObservationBuilder(
		user_id=None,
		chat_id="no-source-chat",
		turn_idx=0,
		user_message="Hello",
	)

	observation = builder.finish(
		response_tool_request={
			"type": "response_to_user",
			"content": "Hello. I can help with joint replacement questions.",
			"key_claims": [],
			"assumptions": [],
			"open_questions": [],
			"source_agreement": {
				"applicable": False,
				"score": None,
				"reason": "No sources were used for a greeting.",
			},
			"confidence": {
				"score": 96,
				"reason": "This is a straightforward greeting and scope response.",
				"uncertainty_reasons": [],
			},
			"escalations": [],
		},
		response_text="Hello. I can help with joint replacement questions.",
		tool_iterations=0,
		duration_ms=1.0,
	)

	assert observation.evaluation is not None
	assert observation.evaluation.source_agreement_score is None
	assert observation.evaluation.source_agreement_reason is not None
	assert observation.evaluation.source_agreement_reason.text == (
		"No sources were used for a greeting."
	)
	assert observation.evaluation.confidence_score == 96
	assert observation.evaluation.uncertainty_reasons == []
	assert observation.evaluation.details["source_agreement_applicable"] is False
	assert observation.evaluation.details["confidence_reason"]["text"] == (
		"This is a straightforward greeting and scope response."
	)


def test_turn_observation_builder_resolves_compact_reference_aliases() -> None:
	matched_text = " When should I call? \n"

	def resolve_reference(reference_type: str, ref: str) -> str:
		if reference_type == "chunk" and ref == "c1":
			return CHUNK_ID
		if reference_type == "image" and ref == "img1":
			return IMAGE_ID
		return ref

	builder = TurnObservationBuilder(
		user_id=None,
		chat_id="alias-observation-chat",
		turn_idx=0,
		user_message="Show me the diagram.",
		reference_resolver=resolve_reference,
	)
	builder.record_tool_call(
		iteration=1,
		request_data={
			"type": "rag_query",
			"query": "urgent symptoms",
			"range_start": 0,
			"range_end": 1,
		},
		model_content=json.dumps(
			{
				"type": "rag_query_result",
				"range_start": 0,
				"range_end": 1,
				"returned_count": 1,
				"range_exhausted": False,
				"results": [
					{
						"rank": 0,
						"chunk_id": "c1",
						"citation": "$cite{c1}",
						"content": "Patients should call their care team.",
						"score": 0.91,
						"matched_embedding_type": "qa",
						"matched_text": matched_text,
						"document": {
							"name": "Patient Guide",
							"filename": "patient-guide.pdf",
						},
						"page_start": 5,
						"page_end": 5,
						"chunk_idx": 3,
					}
				],
			}
		),
		duration_ms=1.0,
	)
	builder.record_tool_call(
		iteration=2,
		request_data={
			"type": "image_ids_from_page_by_chunk",
			"chunk_id": "c1",
		},
		model_content=json.dumps(
			{
				"type": "image_ids_from_page_by_chunk_result",
				"chunk_id": "c1",
				"image_ids": ["img1"],
				"images": [
					{
						"image_id": "img1",
						"embed": "$image{img1}",
						"source": {"chunk_id": "c1"},
					}
				],
			}
		),
		duration_ms=1.0,
	)

	observation = builder.finish(
		response_tool_request={
			"type": "response_to_user",
			"content": "See the source $cite{c1} and image $image{img1}.",
			"key_claims": [
				{
					"claim": "The source supports calling the care team.",
					"citation_chunk_ids": ["c1"],
				}
			],
		},
		response_text="See the source $cite{c1} and image $image{img1}.",
		tool_iterations=2,
		duration_ms=5.0,
	)

	assert observation.tool_calls[0].retrieval is not None
	assert observation.tool_calls[0].retrieval.retrieval_kind == "semantic"
	assert observation.tool_calls[0].retrieval.text_search_mode is None
	assert observation.tool_calls[0].retrieval.case_sensitive is None
	assert observation.tool_calls[0].retrieval.chunks[0].dc_id == CHUNK_ID
	assert observation.tool_calls[0].retrieval.chunks[0].matched_text == matched_text
	assert observation.tool_calls[1].request_details["chunk_id"] == CHUNK_ID
	assert observation.tool_calls[1].result_details["chunk_id"] == CHUNK_ID
	assert observation.tool_calls[1].result_details["image_ids"] == [IMAGE_ID]
	assert observation.tool_calls[1].result_details["images"][0]["image_id"] == IMAGE_ID
	assert observation.tool_calls[1].result_details["images"][0]["embed"] == (
		f"$image{{{IMAGE_ID}}}"
	)
	assert (
		observation.tool_calls[1].result_details["images"][0]["source"]["chunk_id"]
		== CHUNK_ID
	)
	assert observation.citations[0].dc_id == CHUNK_ID
	assert observation.claims[0].citation_chunk_ids == [CHUNK_ID]


def test_non_retrieval_tool_observation_never_logs_query_or_pattern_plaintext() -> None:
	builder = TurnObservationBuilder(
		user_id=None,
		chat_id="defensive-request-redaction-chat",
		turn_idx=0,
		user_message="Show me nearby context.",
	)
	builder.record_tool_call(
		iteration=1,
		request_data={
			"type": "rag_neighbor",
			"chunk_id": CHUNK_ID,
			"direction": "down",
			"query": "private semantic query",
			"pattern": "private direct-search pattern",
		},
		model_content=json.dumps(
			{
				"type": "rag_neighbor_result",
				"chunk_id": CHUNK_ID,
				"direction": "down",
				"neighbor": None,
			}
		),
		duration_ms=1.0,
	)

	request_details = builder.finish(
		response_tool_request={
			"type": "response_to_user",
			"content": "There is no following chunk.",
			"key_claims": [],
		},
		response_text="There is no following chunk.",
		tool_iterations=1,
		duration_ms=2.0,
	).tool_calls[0].request_details

	assert request_details == {
		"type": "rag_neighbor",
		"chunk_id": CHUNK_ID,
		"direction": "down",
	}


def test_direct_text_search_observation_persists_typed_retrieval() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		builder = TurnObservationBuilder(
			user_id=None,
			chat_id="direct-text-observation-chat",
			turn_idx=0,
			user_message="Find the exact care-team phrase.",
		)
		builder.record_tool_call(
			iteration=1,
			request_data={
				"type": "rag_text_search",
				"pattern": "care team",
				"search_mode": "literal",
				"case_sensitive": False,
				"range_start": 0,
				"range_end": 10,
				"document_name": None,
				"document_filename": "patient-guide.pdf",
			},
			model_content=json.dumps(
				{
					"type": "rag_text_search_result",
					"pattern": "care team",
					"search_mode": "literal",
					"case_sensitive": False,
					"range_start": 0,
					"range_end": 10,
					"document_filter": {
						"name": None,
						"filename": "patient-guide.pdf",
					},
					"returned_count": 1,
					"range_exhausted": True,
					"matched_chunk_count": 1,
					"db_duration_ms": 2.5,
					"results": [
						{
							"rank": 0,
							"chunk_id": CHUNK_ID,
							"content": "Patients should call their care team.",
							"document": {
								"name": "Patient Guide",
								"filename": "patient-guide.pdf",
							},
							"page_start": 5,
							"page_end": 5,
							"chunk_idx": 3,
						}
					],
				}
			),
			duration_ms=3.0,
		)
		observation = builder.finish(
			response_tool_request={
				"type": "response_to_user",
				"content": "I found the exact phrase.",
				"key_claims": [],
			},
			response_text="I found the exact phrase.",
			tool_iterations=1,
			duration_ms=4.0,
		)

		retrieval = observation.tool_calls[0].retrieval
		assert retrieval is not None
		assert retrieval.retrieval_kind == "text"
		assert retrieval.text_search_mode == "literal"
		assert retrieval.case_sensitive is False
		assert retrieval.candidate_embedding_count is None
		assert retrieval.unique_chunk_count == 1
		assert retrieval.score_top is None
		assert retrieval.embedding_duration_ms is None
		assert retrieval.db_duration_ms == 2.5

		write_chat_turn_observation(
			observation,
			tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)
		with connect_rag() as conn:
			with conn.transaction():
				stored_retrieval = conn.execute(
					sql.SQL(
						"""
						SELECT
							retrieval_kind,
							text_search_mode,
							case_sensitive,
							query_text,
							unique_chunk_count,
							candidate_embedding_count,
							score_top,
							embedding_duration_ms,
							db_duration_ms
						FROM {}
						"""
					).format(
						sql.Identifier(
							TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_observations
						)
					)
				).fetchone()
				stored_chunk = conn.execute(
					sql.SQL(
						"""
						SELECT score, matched_embedding_type, matched_text
						FROM {}
						"""
					).format(
						sql.Identifier(
							TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_chunks
						)
					)
				).fetchone()
				tool_type = conn.execute(
					sql.SQL("SELECT tool_type FROM {}").format(
						sql.Identifier(
							TEST_OBSERVABILITY_TABLES.chat_tool_call_observations
						)
					)
				).fetchone()[0]

		assert stored_retrieval == (
			"text",
			"literal",
			False,
			"care team",
			1,
			None,
			None,
			None,
			2.5,
		)
		assert stored_chunk == (None, None, None)
		assert tool_type == "rag_text_search"
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_recall_tool_observation_hashes_id_and_omits_transcript() -> None:
	builder = TurnObservationBuilder(
		user_id=None,
		chat_id="recall-observation-chat",
		turn_idx=0,
		user_message="What did we discuss before?",
	)

	builder.record_tool_call(
		iteration=1,
		request_data={"type": "recall_past_chat", "chat_id": "past-chat"},
		model_content=json.dumps(
			{
				"type": "recall_past_chat_result",
				"chat_id": "past-chat",
				"title": "zztop private title",
				"summary": "zztop private summary",
				"message_count": 2,
				"transcript": [
					{"role": "user", "content": "zztop private user text"},
					{"role": "assistant", "content": "zztop private CARIS text"},
				],
			}
		),
		duration_ms=1.0,
	)

	tool_call = builder.finish(
		response_tool_request={
			"type": "response_to_user",
			"content": "I checked the earlier chat.",
		},
		response_text="I checked the earlier chat.",
		tool_iterations=1,
		duration_ms=2.0,
	).tool_calls[0]

	assert tool_call.tool_type == "recall_past_chat"
	assert tool_call.request_details == {
		"type": "recall_past_chat",
		"chat_id_hash": hash_text("past-chat"),
	}
	assert tool_call.result_details["chat_id_hash"] == hash_text("past-chat")
	assert tool_call.result_details["message_count"] == 2
	assert tool_call.result_details["transcript_chars"] == (
		len("zztop private user text") + len("zztop private CARIS text")
	)
	assert tool_call.result_details["transcript_omitted"] is True
	assert "zztop" not in json.dumps(tool_call.request_details)
	assert "zztop" not in json.dumps(tool_call.result_details)


def test_failed_turn_observation_hashes_exception_message() -> None:
	private_detail = "zztop private provider payload"
	builder = TurnObservationBuilder(
		user_id=None,
		chat_id="failed-observation-chat",
		turn_idx=0,
		user_message="I need help.",
	)

	observation = builder.failed(
		exception=RuntimeError(private_detail),
		tool_iterations=1,
		duration_ms=2.0,
	)

	assert observation.details["exception_type"] == "RuntimeError"
	assert observation.details["exception_message"] == {
		"mode": "sha3_256",
		"sha3_256": hash_text(private_detail),
		"chars": len(private_detail),
	}
	assert private_detail not in json.dumps(observation.details)


def test_observation_writer_replaces_nul_chars_before_postgres_insert() -> None:
	def contains_nul(value) -> bool:
		if isinstance(value, str):
			return "\x00" in value
		if isinstance(value, dict):
			return any(
				contains_nul(key) or contains_nul(item)
				for key, item in value.items()
			)
		if isinstance(value, list):
			return any(contains_nul(item) for item in value)
		if isinstance(value, tuple):
			return any(contains_nul(item) for item in value)
		return False

	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		builder = TurnObservationBuilder(
			user_id=None,
			chat_id="nul-observation-chat",
			turn_idx=0,
			user_message="Temperature increased by 6\x00b0C.",
		)
		response_tool_request = {
			"type": "response_to_user",
			"content": "36\x00b0C would become 42\x00b0C.",
			"chat_summary": "User asked about a 6\x00b0C increase.",
			"key_claims": [
				{
					"claim": "36\x00b0C plus 6\x00b0C is 42\x00b0C.",
					"citation_chunk_ids": [],
				}
			],
			"assumptions": ["The starting temperature was 36\x00b0C."],
			"open_questions": ["Was the baseline actually 36\x00b0C?"],
			"source_agreement": {
				"applicable": False,
				"score": None,
				"reason": "No sources were used for this arithmetic\x00response.",
			},
			"confidence": {
				"score": 90,
				"reason": "The arithmetic is straightforward\x00.",
				"uncertainty_reasons": [
					{
						"reason": "insufficient_user_context",
						"weight": 1.0,
						"explanation": "The starting temperature was inferred\x00.",
					}
				],
			},
			"escalations": [
				{
					"type": "medical",
					"priority": 50,
					"reason": "A 6\x00b0C temperature increase could be clinically important.",
				}
			],
			"new_chat_recommendation": {
				"recommended": True,
				"confidence": 70,
				"user_facing_reason": "This is a separate temperature\x00question.",
			},
		}
		observation = builder.finish(
			response_tool_request=response_tool_request,
			response_text=response_tool_request["content"],
			tool_iterations=0,
			duration_ms=10.0,
		)

		write_chat_turn_observation(
			observation,
			tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with connect_rag() as conn:
			with conn.transaction():
				turn = conn.execute(
					sql.SQL(
						"""
						SELECT user_message_text, response_text, details
						FROM {}
						"""
					).format(
						sql.Identifier(
							TEST_OBSERVABILITY_TABLES.chat_turn_observations
						)
					)
				).fetchone()
				claim = conn.execute(
					sql.SQL("SELECT claim_text FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_response_claims)
					)
				).fetchone()
				notes = conn.execute(
					sql.SQL(
						"""
						SELECT content_text
						FROM {}
						ORDER BY note_type, note_idx
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_notes)
					)
				).fetchall()
				evaluation = conn.execute(
					sql.SQL(
						"""
						SELECT source_agreement_reason_text, uncertainty_reasons, details
						FROM {}
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_evaluations)
					)
				).fetchone()
				escalation = conn.execute(
					sql.SQL("SELECT reason_text FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_escalations)
					)
				).fetchone()

		stored_values = {
			"turn": turn,
			"claim": claim,
			"notes": notes,
			"evaluation": evaluation,
			"escalation": escalation,
		}
		assert not contains_nul(stored_values)
		assert turn[0] == "Temperature increased by 6 b0C."
		assert turn[1] == "36 b0C would become 42 b0C."
		assert claim[0] == "36 b0C plus 6 b0C is 42 b0C."
		assert escalation[0] == (
			"A 6 b0C temperature increase could be clinically important."
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_simple_chat_writes_turn_observation_live_tables(monkeypatch) -> None:
	monkeypatch.setenv(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, "true")
	monkeypatch.setattr(
		simple_chat_module,
		"try_write_rag_log",
		lambda *args, **kwargs: None,
	)
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		_insert_test_rag_source()
		user = create_user(
			"patient",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		responses = iter(
			[
				json.dumps(
					{
						"type": "rag_query",
						"query": "red incision after joint replacement",
						"range_start": 0,
						"range_end": 1,
					}
				),
				json.dumps(
					{"type": "see_page_containing_chunk", "chunk_id": CHUNK_ID}
				),
				json.dumps(
					{
						"type": "response_to_user",
						"content": f"Call your care team about a red incision $cite{{{CHUNK_ID}}}.",
						"title": "Red Incision Guidance",
						"chat_summary": "User asked about a red incision after joint replacement.",
						"themes": [
							{
								"theme": "wound_incision",
								"subtheme": "redness_warmth",
								"confidence": 88,
							},
							{
								"theme": "possible_complication",
								"subtheme": "infection_red_flags",
								"confidence": 64,
							},
						],
						"key_claims": [
							{
								"claim": "A red incision should be discussed with the care team.",
								"citation_chunk_ids": [CHUNK_ID],
							}
						],
						"assumptions": ["The user is asking about their own incision."],
						"open_questions": ["Is there drainage or fever?"],
						"source_agreement": {
							"applicable": True,
							"score": 90,
							"reason": "The cited source directly supports contacting the care team.",
						},
						"confidence": {
							"score": 72,
							"reason": "The cited source supports the core advice, with symptom details still missing.",
							"uncertainty_reasons": [
								{
									"reason": "insufficient_user_context",
									"weight": 1.0,
									"explanation": "The user did not describe other symptoms.",
								}
							],
						},
						"escalations": [
							{
								"type": "medical",
								"priority": 80,
								"reason": "Incision redness may need clinical review.",
							}
						],
						"new_chat_recommendation": {
							"recommended": True,
							"confidence": 82,
							"user_facing_reason": (
								"This question seems separate from the earlier topic."
							),
						},
						"global_memory_updates": {},
						"personal_memory_updates": {},
					}
				),
			]
		)
		dispatcher = SimpleChatToolDispatcher(
			rag_query=lambda query, n_res: [_retrieved_chunk()],
			page_renderer=lambda chunk_id: PdfRenderedPage(
				source=_source(chunk_id),
				image=_image("pdfpage_" + chunk_id),
			),
		)
		service = SimpleChatService(
			dispatcher=dispatcher,
			llm_responder=lambda messages: LLMStructuredResponse(
				output_text=next(responses),
				usage=LLMUsage(
					model=USER_FACING_LLM_MODEL,
					reasoning_effort="low",
					input_tokens=100,
					cached_input_tokens=10,
					cache_write_input_tokens=5,
					output_tokens=25,
					total_tokens=125,
					estimated_cost_usd=0.001,
				),
			),
			observation_writer=lambda observation: write_chat_turn_observation(
				observation,
				tables=TEST_OBSERVABILITY_TABLES,
				rag_tables=TEST_TABLES,
			),
		)

		service.handle_user_message(
			"obs-chat",
			"My incision is red",
			user_id=user.user_id,
		)

		rows = _load_observation_rows()

		assert rows["turn"] == (
			user.user_id,
			"finished",
			1,
			1,
			"plaintext",
			"My incision is red",
			f"Call your care team about a red incision $cite{{{CHUNK_ID}}}.",
		)
		assert rows["turn_details"]["new_chat_recommendation"] == {
			"recommended": True,
			"confidence": 82,
			"user_facing_reason": "This question seems separate from the earlier topic.",
			"user_facing_reason_storage": {
				"mode": "plaintext",
				"sha3_256": hash_text(
					"This question seems separate from the earlier topic."
				),
				"chars": len("This question seems separate from the earlier topic."),
			},
		}
		assert rows["tool_call_count"] == 2
		assert rows["retrieval"] == (
			1,
			1,
			"red incision after joint replacement",
			"plaintext",
			None,
			None,
		)
		assert rows["retrieval_chunk"] == (
			CHUNK_ID,
			DOC_ID,
			"Patients should call their care team for urgent symptoms.",
		)
		assert rows["citation"] == (CHUNK_ID, DOC_ID, "Patient Guide")
		assert rows["claim"] == (
			"A red incision should be discussed with the care team.",
			1,
		)
		assert rows["note_count"] == 2
		assert rows["evaluation"][:4] == (
			90,
			"The cited source directly supports contacting the care team.",
			72,
			"plaintext",
		)
		assert rows["evaluation"][4][0]["explanation"]["mode"] == "plaintext"
		assert rows["evaluation"][4][0]["explanation"]["text"] == (
			"The user did not describe other symptoms."
		)
		assert rows["evaluation"][5]["source_agreement_applicable"] is True
		assert rows["evaluation"][5]["confidence_reason"]["text"] == (
			"The cited source supports the core advice, with symptom details still missing."
		)
		assert rows["turn_details"]["theme_count"] == 2
		assert rows["turn_details"]["primary_theme"] == {
			"theme_key": "wound_incision",
			"theme_label": "Wound And Incision",
			"subtheme_key": "redness_warmth",
			"subtheme_label": "Redness Or Warmth",
			"confidence": 88,
		}
		assert rows["theme"] == (
			0,
			"wound_incision",
			"redness_warmth",
			88,
			True,
			CARIS_VERSION,
		)
		assert rows["escalation"] == (
			"medical",
			80,
			"Incision redness may need clinical review.",
			"plaintext",
		)

		dashboard = load_admin_dashboard(TEST_OBSERVABILITY_TABLES)

		assert dashboard.summary.turn_count == 1
		assert dashboard.summary.retrieval_count == 1
		assert dashboard.summary.unread_escalation_count == 1
		assert dashboard.summary.total_claims == 1
		assert dashboard.summary.total_notes == 2
		assert dashboard.summary.total_llm_calls == 3
		assert dashboard.summary.total_input_tokens == 300
		assert dashboard.summary.total_output_tokens == 75
		assert dashboard.summary.total_tokens == 375
		assert dashboard.summary.total_estimated_cost_usd == pytest.approx(0.003)
		assert dashboard.model_usage[0].model == f"{USER_FACING_LLM_MODEL} (low)"
		assert dashboard.model_usage[0].call_count == 3
		assert dashboard.model_usage[0].cache_write_input_tokens == 15
		assert dashboard.costly_turns[0].total_tokens == 375
		assert dashboard.costly_turns[0].models == [
			f"{USER_FACING_LLM_MODEL} (low)"
		]
		assert dashboard.charts.model_usage["labels"] == [
			dashboard.activity_days[0].day.isoformat()
		]
		assert dashboard.charts.model_usage["datasets"][0]["label"] == (
			USER_FACING_LLM_MODEL
		)
		assert dashboard.charts.model_usage["datasets"][0]["data"][0] == (
			pytest.approx(0.003)
		)
		assert dashboard.escalation_queue.new_groups[0].items[0].escalation_type == "medical"
		assert dashboard.escalation_queue.new_groups[0].items[0].reason_text == (
			"Incision redness may need clinical review."
		)
		assert dashboard.escalation_queue.new_row_count == 1
		assert dashboard.top_documents[0].document_name == "Patient Guide"
		assert dashboard.user_summaries[0].username == "patient"
		assert {row.tool_type: row.call_count for row in dashboard.tool_usage} == {
			"rag_query": 1,
			"see_page_containing_chunk": 1,
		}
		assert {row.item_type for row in dashboard.recent_text} == {
			"assumption",
			"claim",
			"open_question",
		}
		assert {
			row.content_text
			for row in dashboard.recent_text
		} == {
			"A red incision should be discussed with the care team.",
			"The user is asking about their own incision.",
			"Is there drainage or fever?",
		}
		assert dashboard.recent_evaluations[0].confidence_score == 72
		assert dashboard.recent_evaluations[0].confidence_reason_text == (
			"The cited source supports the core advice, with symptom details still missing."
		)
		assert dashboard.recent_evaluations[0].source_agreement_reason_text == (
			"The cited source directly supports contacting the care team."
		)
		assert dashboard.charts.activity["turns"] == [1]
		assert dashboard.charts.themes == {
			"labels": ["Wound And Incision"],
			"counts": [1],
		}
		queue_themes = dashboard.escalation_queue.new_groups[0].themes
		assert [
			(theme.display_label, theme.count, theme.indent_level)
			for theme in queue_themes
		] == [
			("Wound And Incision", 1, 0),
			("Redness Or Warmth", 1, 1),
			("Possible Complication", 1, 0),
			("Infection Red Flags", 1, 1),
		]
		assert queue_themes[0].confidence == 88
		assert dashboard.theme_taxonomy[-1].key == "other"

		turn_detail = load_admin_turn_detail(
			dashboard.recent_turns[0].turn_id,
			TEST_OBSERVABILITY_TABLES,
		)

		assert turn_detail is not None
		assert turn_detail.turn["username"] == "patient"
		assert len(turn_detail.tools) == 2
		assert len(turn_detail.retrievals) == 1
		assert len(turn_detail.retrieval_chunks) == 1
		assert len(turn_detail.citations) == 1
		assert len(turn_detail.claims) == 1
		assert len(turn_detail.claim_citations) == 1
		assert len(turn_detail.notes) == 2
		assert turn_detail.evaluation is not None
		assert turn_detail.evaluation["confidence_score"] == 72
		assert len(turn_detail.themes) == 2
		assert turn_detail.themes[0]["theme_label"] == "Wound And Incision"
		assert turn_detail.themes[0]["subtheme_label"] == "Redness Or Warmth"
		assert [
			(theme.display_label, theme.count, theme.indent_level)
			for theme in turn_detail.chat_history[0]["themes"]
		] == [
			("Wound And Incision", 1, 0),
			("Redness Or Warmth", 1, 1),
			("Possible Complication", 1, 0),
			("Infection Red Flags", 1, 1),
		]
		assert len(turn_detail.escalations) == 1
		assert turn_detail.claims[0]["claim_text"] == (
			"A red incision should be discussed with the care team."
		)
		assert {note["content_text"] for note in turn_detail.notes} == {
			"The user is asking about their own incision.",
			"Is there drainage or fever?",
		}
		assert turn_detail.retrievals[0]["query_text"] == (
			"red incision after joint replacement"
		)
		assert turn_detail.retrieval_chunks[0]["chunk_content"] == (
			"Patients should call their care team for urgent symptoms."
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_admin_activity_counts_turn_once_with_multiple_escalations() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		builder = TurnObservationBuilder(
			user_id=None,
			chat_id="multi-escalation-chat",
			turn_idx=0,
			user_message="I have concerning symptoms.",
		)
		response_tool_request = {
			"type": "response_to_user",
			"content": "Please contact your care team.",
			"key_claims": [],
			"assumptions": [],
			"open_questions": [],
			"source_agreement": {
				"applicable": False,
				"score": None,
				"reason": "No sources were used for this safe escalation response.",
			},
			"confidence": {
				"score": 70,
				"reason": "The escalation response is appropriate but symptom details are limited.",
				"uncertainty_reasons": [],
			},
			"escalations": [
				{
					"type": "medical",
					"priority": 82,
					"reason": "The described symptoms may need clinical review.",
				},
				{
					"type": "other",
					"priority": 65,
					"reason": "The message may require non-clinical follow-up.",
				},
			],
		}
		write_chat_turn_observation(
			builder.finish(
				response_tool_request=response_tool_request,
				response_text=response_tool_request["content"],
				tool_iterations=0,
				duration_ms=120.0,
				llm_usage_records=[
					{
						"model": "gpt-test",
						"reasoning_effort": "none",
						"input_tokens": 10,
						"output_tokens": 5,
						"total_tokens": 15,
						"estimated_cost_usd": 2.5,
					}
				],
			),
			tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		dashboard = load_admin_dashboard(TEST_OBSERVABILITY_TABLES)

		assert dashboard.summary.turn_count == 1
		assert dashboard.summary.unread_escalation_count == 2
		assert dashboard.charts.activity["turns"] == [1]
		assert dashboard.charts.activity["escalations"] == [1]
		assert dashboard.charts.quality["estimated_cost_usd"] == [2.5]
		assert dashboard.charts.quality["total_tokens"] == [15]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def _write_escalation_turn(
	chat_id: str,
	turn_idx: int,
	escalations: list[dict[str, object]],
) -> str:
	builder = TurnObservationBuilder(
		user_id=None,
		chat_id=chat_id,
		turn_idx=turn_idx,
		user_message=f"Concern at turn {turn_idx}.",
	)
	response_tool_request = {
		"type": "response_to_user",
		"content": "Please contact your care team.",
		"key_claims": [],
		"assumptions": [],
		"open_questions": [],
		"source_agreement": {"applicable": False, "score": None, "reason": "n/a"},
		"confidence": {"score": 70, "reason": "ok", "uncertainty_reasons": []},
		"escalations": escalations,
		"global_memory_updates": {},
	}
	observation = builder.finish(
		response_tool_request=response_tool_request,
		response_text=response_tool_request["content"],
		tool_iterations=0,
		duration_ms=100.0,
		llm_usage_records=[],
	)
	write_chat_turn_observation(
		observation,
		tables=TEST_OBSERVABILITY_TABLES,
		rag_tables=TEST_TABLES,
	)
	return observation.turn_id


def _write_medical_escalation_turn(chat_id: str, turn_idx: int, priority: int) -> str:
	return _write_escalation_turn(
		chat_id,
		turn_idx,
		[
			{
				"type": "medical",
				"priority": priority,
				"reason": f"reason-{turn_idx}",
			}
		],
	)


def test_escalation_queue_highest_priority_grouping_and_grouped_ack() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		# One chat renders as one review card. Its card priority is the highest
		# visible priority, and its details contain one row per escalation type.
		turn_ids = {
			0: _write_medical_escalation_turn("agg-chat", 0, 40),
			1: _write_medical_escalation_turn("agg-chat", 1, 90),
			2: _write_medical_escalation_turn("agg-chat", 2, 70),
			3: _write_escalation_turn(
				"agg-chat",
				3,
				[
					{
						"type": "social",
						"priority": 88,
						"reason": "social barrier",
					},
					{
						"type": "contact_request",
						"priority": 86,
						"reason": "needs human contact",
					},
				],
			),
		}
		all_window = resolve_admin_time_window("all")
		all_filters = EffectiveEscalationFilters(
			escalation_types=ALL_ESCALATION_TYPES,
			priority_threshold=0,
			time_window=all_window,
		)

		queue = load_escalation_queue(all_filters, TEST_OBSERVABILITY_TABLES)
		assert len(queue.new_groups) == 1
		group = queue.new_groups[0]
		assert group.escalation_types == ("medical", "social", "contact_request")
		assert group.priority == 90
		assert group.contributing_count == 5
		assert group.representative_turn_id == turn_ids[1]
		assert [item.reason_text for item in group.items] == [
			"reason-1",
			"social barrier",
			"needs human contact",
		]
		assert queue.new_row_count == 5

		# A security-only lens sees no patient-care group.
		security_filters = EffectiveEscalationFilters(
			escalation_types=("security",),
			priority_threshold=0,
			time_window=all_window,
		)
		assert load_escalation_queue(
			security_filters, TEST_OBSERVABILITY_TABLES
		).new_groups == ()

		# A threshold of 80 keeps one chat card but only includes rows at or above
		# the threshold.
		high_filters = EffectiveEscalationFilters(
			escalation_types=ALL_ESCALATION_TYPES,
			priority_threshold=80,
			time_window=all_window,
		)
		high_queue = load_escalation_queue(high_filters, TEST_OBSERVABILITY_TABLES)
		assert high_queue.new_row_count == 3
		assert high_queue.new_groups[0].contributing_count == 3
		assert high_queue.new_groups[0].priority == 90
		assert high_queue.new_groups[0].escalation_types == (
			"medical",
			"social",
			"contact_request",
		)
		high_dashboard = load_admin_dashboard(
			TEST_OBSERVABILITY_TABLES,
			escalation_filters=high_filters,
		)
		assert high_dashboard.charts.activity["escalations"] == [1]
		security_dashboard = load_admin_dashboard(
			TEST_OBSERVABILITY_TABLES,
			escalation_filters=security_filters,
		)
		assert security_dashboard.charts.activity["escalations"] == [0]

		# Grouped ack at threshold 80 marks only the rows the admin can see.
		# Sub-threshold rows stay new for a wider lens.
		updated = update_escalation_group_review(
			high_queue.new_groups[0].representative_escalation_id,
			"read",
			None,
			high_filters,
			TEST_OBSERVABILITY_TABLES,
		)
		assert updated == 3

		# A threshold-0 lens still sees the chat, now with the high-priority rows
		# acked: card priority drops to 70 and the count to 2.
		after = load_escalation_queue(all_filters, TEST_OBSERVABILITY_TABLES)
		assert len(after.new_groups) == 1
		assert after.new_groups[0].priority == 70
		assert after.new_groups[0].contributing_count == 2
		assert after.new_row_count == 2

		# The reconstructed chat history drill-in lists all sibling turns.
		detail = load_admin_turn_detail(turn_ids[0], TEST_OBSERVABILITY_TABLES)
		assert detail is not None
		assert [h["turn_idx"] for h in detail.chat_history] == [0, 1, 2, 3]
		multi_type_history_turn = detail.chat_history[3]
		assert multi_type_history_turn["highest_priority"] == 88
		assert multi_type_history_turn["escalation_types"] == (
			"social",
			"contact_request",
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_admin_dashboard_time_window_filters_turn_observability() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		recent_turn_id = _write_basic_observation(
			"window-recent-chat",
			"Recent dashboard turn.",
			15,
			0.15,
		)
		old_turn_id = _write_basic_observation(
			"window-old-chat",
			"Old dashboard turn.",
			40,
			0.4,
		)
		with connect_rag() as conn:
			with conn.transaction():
				conn.execute(
					sql.SQL(
						"""
						UPDATE {}
						SET started_at = now() - interval '2 hours',
							responded_at = now() - interval '2 hours' + interval '1 second'
						WHERE turn_id = %s
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_observations)
					),
					(old_turn_id,),
				)

		last_hour = load_admin_dashboard(
			TEST_OBSERVABILITY_TABLES,
			resolve_admin_time_window("1h"),
		)
		all_time = load_admin_dashboard(
			TEST_OBSERVABILITY_TABLES,
			resolve_admin_time_window("all"),
		)

		assert last_hour.time_window.key == "1h"
		assert last_hour.summary.turn_count == 1
		assert last_hour.summary.total_llm_calls == 1
		assert last_hour.summary.total_tokens == 15
		assert last_hour.summary.total_estimated_cost_usd == pytest.approx(0.15)
		assert [row.turn_id for row in last_hour.recent_turns] == [recent_turn_id]
		assert [row.turn_id for row in last_hour.recent_evaluations] == [recent_turn_id]
		assert last_hour.charts.activity["turns"] == [1]
		assert all_time.time_window.key == "all"
		assert all_time.summary.turn_count == 2
		assert all_time.summary.total_llm_calls == 2
		assert all_time.summary.total_tokens == 55
		assert all_time.summary.total_estimated_cost_usd == pytest.approx(0.55)
		assert {row.turn_id for row in all_time.recent_turns} == {
			recent_turn_id,
			old_turn_id,
		}
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_claim_details_persist_hidden_support_chunk_ids() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		_insert_test_rag_source()
		builder = TurnObservationBuilder(
			user_id=None,
			chat_id="hidden-claim-support-chat",
			turn_idx=0,
			user_message="What should I do?",
		)
		response_tool_request = {
			"type": "response_to_user",
			"content": "Please contact your care team.",
			"key_claims": [
				{
					"claim": "The user should contact their care team.",
					"citation_chunk_ids": [CHUNK_ID],
				}
			],
			"assumptions": [],
			"open_questions": [],
			"source_agreement": {
				"applicable": True,
				"score": 80,
				"reason": "The hidden support chunk was used for the claim.",
			},
			"confidence": {
				"score": 80,
				"reason": "The response is grounded in the support chunk.",
				"uncertainty_reasons": [],
			},
			"escalations": [],
		}
		observation = builder.finish(
			response_tool_request=response_tool_request,
			response_text=response_tool_request["content"],
			tool_iterations=0,
			duration_ms=10.0,
		)
		write_chat_turn_observation(
			observation,
			tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		turn_detail = load_admin_turn_detail(
			observation.turn_id,
			TEST_OBSERVABILITY_TABLES,
		)

		assert turn_detail is not None
		assert len(turn_detail.claims) == 1
		assert turn_detail.claim_citations == ()
		assert turn_detail.claims[0]["linked_citation_count"] == 0
		assert turn_detail.claims[0]["details"]["citation_chunk_ids"] == [CHUNK_ID]
		assert turn_detail.claims[0]["details"]["linked_citation_chunk_ids"] == []
		assert turn_detail.claims[0]["details"]["unlinked_citation_chunk_ids"] == [
			CHUNK_ID
		]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_admin_turn_detail_response_display_text_strips_inline_markers() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		response_text = (
			"Use your walker when needed $cite{c1}.\n"
			"$cite{c2} $image{img1}\n\n"
			"Send a photo if your care team asks for one $image{img2}."
		)
		turn_id = _write_basic_observation(
			"admin-display-marker-chat",
			response_text,
			total_tokens=30,
			estimated_cost_usd=0.01,
		)

		turn_detail = load_admin_turn_detail(turn_id, TEST_OBSERVABILITY_TABLES)

		assert turn_detail is not None
		assert turn_detail.turn["response_text"] == response_text
		assert turn_detail.turn["citation_count"] == 2
		assert turn_detail.turn["details"]["image_count"] == 2
		assert turn_detail.turn["response_display_text"] == (
			"Use your walker when needed.\n\n"
			"Send a photo if your care team asks for one."
		)
		assert turn_detail.chat_history[0]["response_display_text"] == (
			turn_detail.turn["response_display_text"]
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def _write_basic_observation(
	chat_id: str,
	response_text: str,
	total_tokens: int,
	estimated_cost_usd: float,
) -> str:
	builder = TurnObservationBuilder(
		user_id=None,
		chat_id=chat_id,
		turn_idx=0,
		user_message=f"Message for {chat_id}",
	)
	response_tool_request = {
		"type": "response_to_user",
		"content": response_text,
		"key_claims": [],
		"assumptions": [],
		"open_questions": [],
		"source_agreement": {
			"applicable": False,
			"score": None,
			"reason": "No sources were needed for this dashboard fixture.",
		},
		"confidence": {
			"score": 90,
			"reason": "Deterministic dashboard fixture.",
			"uncertainty_reasons": [],
		},
		"escalations": [],
	}
	observation = builder.finish(
		response_tool_request=response_tool_request,
		response_text=response_text,
		tool_iterations=0,
		duration_ms=100.0,
		llm_usage_records=[
			{
				"model": "gpt-test",
				"reasoning_effort": "none",
				"input_tokens": total_tokens - 5,
				"output_tokens": 5,
				"total_tokens": total_tokens,
				"estimated_cost_usd": estimated_cost_usd,
			}
		],
	)
	write_chat_turn_observation(
		observation,
		tables=TEST_OBSERVABILITY_TABLES,
		rag_tables=TEST_TABLES,
	)
	return observation.turn_id


def _insert_test_rag_source() -> None:
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						doc_id,
						emb_mod_slug,
						extractor_slug,
						name,
						filename,
						content_hash,
						extracted_text_hash
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s)
					"""
				).format(sql.Identifier(TEST_TABLES.documents)),
				(
					DOC_ID,
					"openai/text-embedding-3-large",
					"pdfminer.six==20260107",
					"Patient Guide",
					"patient-guide.pdf",
					"e" * 64,
					"f" * 64,
				),
			)
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						dc_id,
						source_doc_id,
						chunk_idx,
						content,
						content_hash,
						page_start,
						page_end
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s)
					"""
				).format(sql.Identifier(TEST_TABLES.document_chunks)),
				(
					CHUNK_ID,
					DOC_ID,
					3,
					"Patients should call their care team for urgent symptoms.",
					"c" * 64,
					5,
					5,
				),
			)


def _load_observation_rows() -> dict[str, object]:
	with connect_rag() as conn:
		with conn.transaction():
			turn = conn.execute(
				sql.SQL(
					"""
					SELECT
						user_id,
						status,
						citation_count,
						response_word_count > 0,
						user_message_logging_mode,
						user_message_text,
						response_text
					FROM {}
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_observations))
			).fetchone()
			turn_details = conn.execute(
				sql.SQL("SELECT details FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_observations)
				)
			).fetchone()
			tool_call_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}").format(
					sql.Identifier(
						TEST_OBSERVABILITY_TABLES.chat_tool_call_observations
					)
				)
			).fetchone()
			retrieval = conn.execute(
				sql.SQL(
					"""
					SELECT
						returned_count,
						range_end,
						query_text,
						query_logging_mode,
						document_name,
						document_filename
					FROM {}
					"""
				).format(
					sql.Identifier(
						TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_observations
					)
				)
			).fetchone()
			retrieval_chunk = conn.execute(
				sql.SQL("SELECT dc_id, doc_id, chunk_content FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_chunks)
				)
			).fetchone()
			citation = conn.execute(
				sql.SQL("SELECT dc_id, doc_id, document_name FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_citations)
				)
			).fetchone()
			claim = conn.execute(
				sql.SQL(
					"""
					SELECT c.claim_text, count(cc.turn_citation_id)
					FROM {} c
					LEFT JOIN {} cc ON cc.claim_id = c.claim_id
					GROUP BY c.claim_id, c.claim_text
					"""
				).format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_response_claims),
					sql.Identifier(
						TEST_OBSERVABILITY_TABLES.chat_response_claim_citations
					),
				)
			).fetchone()
			note_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_notes)
				)
			).fetchone()
			evaluation = conn.execute(
				sql.SQL(
					"""
					SELECT
						source_agreement_score,
						source_agreement_reason_text,
						confidence_score,
						source_agreement_reason_logging_mode,
						uncertainty_reasons,
						details
					FROM {}
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_evaluations))
			).fetchone()
			escalation = conn.execute(
				sql.SQL(
					"""
					SELECT
						escalation_type,
						priority,
						reason_text,
						reason_logging_mode
					FROM {}
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_escalations))
			).fetchone()
			theme = conn.execute(
				sql.SQL(
					"""
					SELECT
						theme_idx,
						theme_key,
						subtheme_key,
						confidence,
						is_primary,
						caris_version
					FROM {}
					ORDER BY theme_idx ASC
					LIMIT 1
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_themes))
			).fetchone()
	return {
		"turn": turn,
		"turn_details": turn_details[0],
		"tool_call_count": tool_call_count[0],
		"retrieval": retrieval,
		"retrieval_chunk": retrieval_chunk,
		"citation": citation,
		"claim": claim,
		"note_count": note_count[0],
		"evaluation": evaluation,
		"theme": theme,
		"escalation": escalation,
	}


def _retrieved_chunk() -> RetrievedChunk:
	return RetrievedChunk(
		chunk=RetrievedDocumentChunk(
			dc_id=CHUNK_ID,
			source_doc_id=DOC_ID,
			chunk_idx=3,
			content="Patients should call their care team for urgent symptoms.",
			content_hash="c" * 64,
			page_start=5,
			page_end=5,
			above_dc_id=None,
			below_dc_id=None,
		),
		document=RetrievedDocument(
			doc_id=DOC_ID,
			emb_mod_slug="openai/text-embedding-3-large",
			extractor_slug="pdfminer.six==20260107",
			name="Patient Guide",
			filename="patient-guide.pdf",
			content_hash="e" * 64,
			extracted_text_hash="f" * 64,
		),
		score=0.91,
		matched_embedding_type="qa",
		matched_text="When should I call my care team?",
	)


def _source(chunk_id: str = CHUNK_ID) -> PdfChunkPageSource:
	return PdfChunkPageSource(
		chunk_id=chunk_id,
		document_id=DOC_ID,
		document_name="Patient Guide",
		filename="patient-guide.pdf",
		page_start=5,
		page_end=5,
		page_number=5,
		chunk_content="Patients should call their care team for urgent symptoms.",
		source_path=Path("patient-guide.pdf"),
	)


def _image(image_id: str) -> PdfImageAsset:
	return PdfImageAsset(
		image_id=image_id,
		source=_source(),
		image_index=0,
		name="page.png",
		mime_type="image/png",
		data=b"\x89PNG\r\n\x1a\n",
		width=10,
		height=20,
	)
