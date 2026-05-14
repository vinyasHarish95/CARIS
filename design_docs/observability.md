The smallest "unit" of an observable statistic is a chat message/turn. Specifically, this is from when the user sends an input, to when the LLM calls `respond_to_user`. These units can then be aggregated across chats, then users, then all users, etc. for composite/broad monitoring and observability. But conceptually, we focus on a single chat message/turn to clearly define what we keep track of.

## Tool use statistics

1. for each of the 5 non-`respond_to_user` tools, how many times they were called for this unit; record timing of each call as well
2. for each RAG retrieval call, collect stats on the returned chunks (per individual call; can be aggregated later):
	a. number of chunks returned
	b. length of each chunk; average
	c. similarity scores: top, lowest, average, median, std.dev, etc.
	d. top source documents by chunk attribution count

## Response statistics

1. response latency (i.e. how long from when user sends input to when LLM calls `respond_to_user`?)
2. number of total citations
3. number of key facts/claims/references/etc. (use a special field in `respond_to_user` to support gathering these details)
	a. for each such, e.g. "use chlorhexidine soap", how many/which citations were used to generate/support this part of the response?
	b. furthermore, what were the used similarity scores, source document attribution, etc.?
	c. these stats will probably be a list of (possibly nested) dicts
4. evidence density: number of citations per 100 words

## Internal monitoring

1. source agreement/coherence: are cited chunks consistent or contradictory across sources?
	a. use a 0 - 100 "agreement" score as judged by the LLM; but we supply the rough range interpretations for stability
2. uncertainty: an LLM-self-authored uncertainty/confidence score from 0 - 100, 100 = fully confident, 0 = absolutely no confidence
	a. include a list of possible reasons for uncertainty, e.g. including but not limited to:
		insufficient_user_context, insufficient_rag_grounding, conflicting_sources, unclear_user_request, etc., and other
		accept a dict[str, float] where .values() adds to 1.0, i.e. each value is how much weight/contribution each reason above has
3. escalation flags:
	a. `mental_escalation`: if the LLM believes user is having mental health issue(s) that should be flagged to admins/medical team
	b. `medical_escalation`: if the LLM believes user has a non-normal/non-expected/etc. medical problem that requires attention
	c. `other_escalation`: a wildcard/other category
	d. value is { "confidence": 0 - 100, "reason": "string" }
