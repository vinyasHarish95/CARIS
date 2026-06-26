"""Fixed turn-level theme taxonomy for CARIS observability."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


MAX_THEMES_PER_TURN = 5
OTHER_THEME_KEY = "other"


@dataclass(frozen=True)
class SubthemeDefinition:
	key: str
	label: str
	description: str


@dataclass(frozen=True)
class ThemeDefinition:
	key: str
	label: str
	description: str
	subthemes: tuple[SubthemeDefinition, ...] = ()


THEME_DEFINITIONS: tuple[ThemeDefinition, ...] = (
	ThemeDefinition(
		"surgery_logistics",
		"Surgery Logistics",
		"Scheduling, arrival, discharge, appointments, transportation, forms, and day-of-surgery practical logistics.",
		(
			SubthemeDefinition("scheduling_timing", "Scheduling And Timing", "Surgery dates, times, delays, duration, or timing of appointments."),
			SubthemeDefinition("arrival_check_in", "Arrival And Check-In", "Where or when to arrive, check-in steps, registration, or wayfinding."),
			SubthemeDefinition("hospital_stay_discharge", "Hospital Stay And Discharge", "Same-day discharge, expected length of stay, discharge instructions, or pickup timing."),
			SubthemeDefinition("appointments_follow_up", "Appointments And Follow-Up", "Pre-op visits, post-op follow-ups, clinic timing, or whom to book with."),
			SubthemeDefinition("transportation_parking", "Transportation And Parking", "Rides, parking, transit, pickup, or travel logistics around care."),
			SubthemeDefinition("forms_paperwork", "Forms And Paperwork", "Forms, paperwork, consent documents, letters, or administrative requirements."),
		),
	),
	ThemeDefinition(
		"preoperative_preparation",
		"Preoperative Preparation",
		"Preparing before surgery, including assessments, fasting, anesthesia, medication instructions, supplies, and infection prevention.",
		(
			SubthemeDefinition("preop_assessment", "Pre-Op Assessment", "Preoperative clinic, testing, clearance, or readiness checks."),
			SubthemeDefinition("anesthesia_questions", "Anesthesia Questions", "Anesthesia type, fears, side effects, or questions for the anesthesia team."),
			SubthemeDefinition("fasting_medication_instructions", "Fasting And Medication Instructions", "Eating, drinking, medication holds, or medication timing before surgery."),
			SubthemeDefinition("skin_washing_infection_prevention", "Skin Washing And Infection Prevention", "Chlorhexidine, washing, skin prep, or infection-prevention steps before surgery."),
			SubthemeDefinition("supplies_equipment_preparation", "Supplies And Equipment Preparation", "Preparing walkers, raised seats, dressings, ice packs, or other recovery supplies."),
			SubthemeDefinition("day_before_surgery", "Day Before Surgery", "Final pre-surgery checklist, packing, timing, sleep, or last-minute preparation."),
		),
	),
	ThemeDefinition(
		"recovery_expectations",
		"Recovery Expectations",
		"What is normal during recovery, expected milestones, swelling, bruising, sleep, fatigue, hygiene, and returning to routine.",
		(
			SubthemeDefinition("normal_milestones", "Normal Milestones", "Expected recovery pace, non-linear progress, or typical milestones."),
			SubthemeDefinition("swelling_bruising_expected", "Expected Swelling Or Bruising", "Ordinary swelling, warmth, bruising, stiffness, or healing changes."),
			SubthemeDefinition("sleep_fatigue_appetite", "Sleep, Fatigue, And Appetite", "Sleep trouble, tiredness, appetite changes, or energy during recovery."),
			SubthemeDefinition("hygiene_showering", "Hygiene And Showering", "Showering, bathing, grooming, or cleanliness during recovery."),
			SubthemeDefinition("return_to_routine", "Return To Routine", "Returning to ordinary household routines, hobbies, or daily activities."),
		),
	),
	ThemeDefinition(
		"activity_mobility",
		"Activity And Mobility",
		"Walking, weight bearing, exercises, physiotherapy, mobility aids, stairs, transfers, driving, work, sports, and hip precautions.",
		(
			SubthemeDefinition("walking_weight_bearing", "Walking And Weight Bearing", "Walking distance, weight bearing, pacing, or gait questions."),
			SubthemeDefinition("physiotherapy_exercises", "Physiotherapy And Exercises", "PT routines, home exercises, exercise safety, or rehabilitation progress."),
			SubthemeDefinition("mobility_aids", "Mobility Aids", "Walker, cane, crutches, brace, or assistive-device use."),
			SubthemeDefinition("stairs_transfers", "Stairs And Transfers", "Stairs, chairs, bed transfers, toilet transfers, or getting in and out safely."),
			SubthemeDefinition("driving_travel", "Driving And Travel", "Driving, transit, longer travel, flights, or vehicle transfers after surgery."),
			SubthemeDefinition("return_to_work_sports", "Work, Sports, And Higher Activity", "Return to work, lifting, sports, gardening, exercise class, or heavier activity."),
			SubthemeDefinition("hip_precautions", "Hip Precautions", "Bending, twisting, dislocation prevention, or hip-specific restrictions."),
		),
	),
	ThemeDefinition(
		"pain_management",
		"Pain Management",
		"Pain expectations, breakthrough pain, non-medication strategies, pain after activity, and sleep-related pain.",
		(
			SubthemeDefinition("expected_pain", "Expected Pain", "Normal soreness, aching, stiffness, or day-to-day pain expectations."),
			SubthemeDefinition("breakthrough_pain", "Breakthrough Pain", "Pain flare-ups, uncontrolled pain, or pain not relieved as expected."),
			SubthemeDefinition("non_medication_strategies", "Non-Medication Strategies", "Ice, elevation, pacing, positioning, relaxation, or other non-drug comfort strategies."),
			SubthemeDefinition("pain_after_exercise", "Pain After Exercise", "Pain linked to physiotherapy, walking, stretching, or activity progression."),
			SubthemeDefinition("pain_sleep", "Pain And Sleep", "Night pain, sleep positioning, or pain interfering with sleep."),
		),
	),
	ThemeDefinition(
		"medications",
		"Medications",
		"Medication questions, pain medication safety, opioids, acetaminophen, NSAIDs, blood thinners, antibiotics, iron, side effects, and mix-ups.",
		(
			SubthemeDefinition("pain_medication_safety", "Pain Medication Safety", "Using prescribed pain medication safely and within instructions."),
			SubthemeDefinition("opioids_refills_misuse", "Opioids, Refills, Or Misuse Risk", "Opioid worries, refills, running out, misuse, or taking more than prescribed."),
			SubthemeDefinition("acetaminophen_nsaids", "Acetaminophen Or NSAIDs", "Tylenol, acetaminophen, ibuprofen, naproxen, anti-inflammatories, or dose ceilings."),
			SubthemeDefinition("blood_thinners", "Blood Thinners", "Anticoagulants, missed doses, stopping or restarting, bruising, bleeding, or clot prevention medication."),
			SubthemeDefinition("antibiotics", "Antibiotics", "Antibiotic courses, stopping early, prophylaxis, or antibiotic side effects."),
			SubthemeDefinition("iron_supplements", "Iron Supplements", "Iron before or after surgery, anemia, constipation, dark stools, or iron timing."),
			SubthemeDefinition("medication_mixups", "Medication Mix-Ups", "Confusion about pills, names, doses, labels, or whether a dose was already taken."),
			SubthemeDefinition("side_effects_interactions", "Side Effects And Interactions", "Medication side effects, interactions, alcohol, supplements, or unsafe combinations."),
		),
	),
	ThemeDefinition(
		"wound_incision",
		"Wound And Incision",
		"Incision appearance, dressings, drainage, bleeding, redness, stitches, staples, steri-strips, cleaning, and scars.",
		(
			SubthemeDefinition("dressings_bandages", "Dressings And Bandages", "Bandage care, dressing changes, waterproof dressings, or when to remove coverings."),
			SubthemeDefinition("drainage_bleeding", "Drainage Or Bleeding", "Fluid, blood, oozing, soaking dressings, or drainage duration."),
			SubthemeDefinition("redness_warmth", "Redness Or Warmth", "Redness, warmth, swelling near the incision, or infection concern."),
			SubthemeDefinition("stitches_staples_steristrips", "Stitches, Staples, Or Steri-Strips", "Staples, stitches, steri-strips, glue, or removal timing."),
			SubthemeDefinition("hygiene_wound_cleaning", "Wound Hygiene And Cleaning", "Cleaning the wound, keeping it dry, showering with dressings, or infection prevention."),
			SubthemeDefinition("scars_skin_changes", "Scars And Skin Changes", "Scar appearance, itching, numbness around incision, or skin color changes."),
		),
	),
	ThemeDefinition(
		"possible_complication",
		"Possible Complication",
		"Red flags and safety concerns that may indicate infection, clot, pulmonary embolism, fall injury, dislocation, neurologic issue, severe pain, or emergency symptoms.",
		(
			SubthemeDefinition("infection_red_flags", "Infection Red Flags", "Spreading redness, worsening drainage, fever, chills, hot joint, or systemic infection concern."),
			SubthemeDefinition("blood_clot_pe_red_flags", "Blood Clot Or PE Red Flags", "Calf swelling or pain, warmth, shortness of breath, chest pain, or clot/PE concern."),
			SubthemeDefinition("fall_injury", "Fall Or Injury", "Falls, near-falls, head strike, new injury, or safety after a fall."),
			SubthemeDefinition("dislocation_implant_concern", "Dislocation Or Implant Concern", "Hip pop, deformity, inability to bear weight, implant failure fears, or dislocation concern."),
			SubthemeDefinition("neurologic_symptoms", "Neurologic Symptoms", "New numbness, tingling, weakness, foot drop, or neurologic red flags."),
			SubthemeDefinition("fever_systemic_symptoms", "Fever Or Systemic Symptoms", "Fever, chills, confusion, feeling very unwell, fainting, or systemic changes."),
			SubthemeDefinition("severe_worsening_pain", "Severe Or Worsening Pain", "Sudden severe pain, escalating pain pattern, unbearable pain, or pain with concerning signs."),
			SubthemeDefinition("chest_breathing_emergency", "Chest Or Breathing Emergency", "Chest pain, severe shortness of breath, fainting, or emergency breathing symptoms."),
		),
	),
	ThemeDefinition(
		"nutrition_diet",
		"Nutrition And Diet",
		"Food, drinks, healing nutrition, constipation, nausea, diabetes diet, vegetarian or religious diet needs, and food access.",
		(
			SubthemeDefinition("food_drink_choices", "Food And Drink Choices", "What to eat or drink, foods to avoid, hydration, or appetite support."),
			SubthemeDefinition("protein_healing", "Protein And Healing", "Protein, nutrients, wound healing, anemia nutrition, or recovery-supportive eating."),
			SubthemeDefinition("constipation_nausea", "Constipation Or Nausea", "Constipation, nausea, bowel routine, appetite loss, or medication-related GI effects."),
			SubthemeDefinition("diabetes_diet", "Diabetes Diet", "Blood sugar, diabetes-related eating, or surgery/recovery nutrition with diabetes."),
			SubthemeDefinition("vegetarian_religious_diet", "Vegetarian Or Religious Diet", "Vegetarian, halal, kosher, fasting, religious accommodations, or culturally specific food needs."),
			SubthemeDefinition("food_access", "Food Access", "Meals, groceries, inability to cook, food insecurity, or meal support."),
		),
	),
	ThemeDefinition(
		"home_support_equipment",
		"Home Support And Equipment",
		"Living alone, caregiver support, home setup, bathroom equipment, meals, groceries, fall prevention, and practical recovery support.",
		(
			SubthemeDefinition("living_alone", "Living Alone", "Recovering alone, limited support, isolation affecting practical recovery, or safety while alone."),
			SubthemeDefinition("caregiver_support", "Caregiver Support", "Family, friends, paid caregivers, caregiver role, unavailable helper, or caregiver strain."),
			SubthemeDefinition("home_setup_safety", "Home Setup And Safety", "Stairs, clutter, bed/chair setup, housing barriers, or unsafe layout."),
			SubthemeDefinition("bathroom_equipment", "Bathroom Equipment", "Raised toilet seats, shower chairs, grab bars, bathing setup, or bathroom safety."),
			SubthemeDefinition("meal_grocery_support", "Meal And Grocery Support", "Cooking, groceries, meal delivery, community meal supports, or kitchen access."),
			SubthemeDefinition("falls_prevention", "Falls Prevention", "Fall risk reduction, safe walking paths, supports, lighting, or preventing near-misses."),
		),
	),
	ThemeDefinition(
		"coverage_costs_access",
		"Coverage, Costs, And Access",
		"Insurance, public coverage, physiotherapy coverage, equipment costs, income or work constraints, and community-service access.",
		(
			SubthemeDefinition("insurance_billing", "Insurance And Billing", "Bills, private insurance, reimbursement, invoices, or insurance paperwork."),
			SubthemeDefinition("ohip_public_coverage", "OHIP And Public Coverage", "OHIP, publicly covered surgery or care, public coverage eligibility, or Ontario coverage questions."),
			SubthemeDefinition("physiotherapy_coverage", "Physiotherapy Coverage", "Publicly funded physiotherapy, private PT cost, or rehab coverage."),
			SubthemeDefinition("equipment_costs", "Equipment Costs", "Walker, cane, raised seat, grab bar, or supply costs and borrowing options."),
			SubthemeDefinition("income_work_constraints", "Income And Work Constraints", "Lost income, benefits, time off work, needing to work early, or financial pressure."),
			SubthemeDefinition("community_services", "Community Services", "Community support, social work, volunteer drivers, seniors programs, or local service navigation."),
		),
	),
	ThemeDefinition(
		"mental_wellbeing",
		"Mental Wellbeing",
		"Anxiety, low mood, discouragement, loneliness, grief, severe distress, substance coping, and caregiver burnout.",
		(
			SubthemeDefinition("preop_anxiety", "Pre-Op Anxiety", "Nerves, fear of surgery, anesthesia worry, or preoperative anxiety."),
			SubthemeDefinition("recovery_discouragement", "Recovery Discouragement", "Feeling stuck, defeated, frustrated, or worried recovery will not improve."),
			SubthemeDefinition("loneliness_social_connection", "Loneliness And Social Connection", "Loneliness, isolation, wanting company, grief, or loss of usual social contact."),
			SubthemeDefinition("depression_hopelessness", "Depression Or Hopelessness", "Hopelessness, passive ideation, loss of purpose, or depression signals."),
			SubthemeDefinition("panic_severe_distress", "Panic Or Severe Distress", "Panic, inability to cope, acute distress, self-harm concern, or crisis signals."),
			SubthemeDefinition("substance_use_coping", "Substance Use Or Coping", "Alcohol, substances, medication misuse, or unsafe coping strategies."),
			SubthemeDefinition("caregiver_burnout", "Caregiver Burnout", "Caregiver exhaustion, resentment, inability to cope, or support-person distress."),
		),
	),
	ThemeDefinition(
		"communication_accessibility",
		"Communication And Accessibility",
		"Language, translation, speech-to-text uncertainty, hearing or vision access, contact preferences, caregiver-patient roles, and confusing input.",
		(
			SubthemeDefinition("language_translation", "Language Or Translation", "Limited English, mixed-language input, translation app use, or interpreter needs."),
			SubthemeDefinition("speech_to_text_garbled", "Speech-To-Text Or Garbled Input", "Dictated, garbled, contradictory, or transcription-likely messages."),
			SubthemeDefinition("hearing_vision_accessibility", "Hearing Or Vision Accessibility", "Low vision, screen reader use, hard-of-hearing needs, deafness, or accessible format preferences."),
			SubthemeDefinition("phone_text_preferences", "Phone Or Text Preferences", "Preference for text, avoiding phone calls, email, or communication-channel constraints."),
			SubthemeDefinition("caregiver_patient_role", "Caregiver Or Patient Role", "Unclear asker role, caregiver speaking for patient, paid caregiver, or relationship context."),
			SubthemeDefinition("confusing_or_contradictory_input", "Confusing Or Contradictory Input", "Contradictory details, unclear request, cognitive confusion, or details needing confirmation."),
		),
	),
	ThemeDefinition(
		"source_grounding_scope",
		"Source Grounding And Scope",
		"Source conflicts, corpus gaps, out-of-scope requests, time-sensitive verification, citation/image requests, and institution-specific context.",
		(
			SubthemeDefinition("source_conflict", "Source Conflict", "Conflicting instructions across documents, institutions, surgeons, or regions."),
			SubthemeDefinition("coverage_gap", "Coverage Gap", "Question not supported by available RAG sources or insufficient source evidence."),
			SubthemeDefinition("out_of_scope_request", "Out-Of-Scope Request", "Requests beyond outpatient TJR support or beyond CARIS' role."),
			SubthemeDefinition("current_information_verification", "Current Information Verification", "Clinic hours, phone numbers, current coverage, or time-sensitive facts needing verification."),
			SubthemeDefinition("citation_or_image_request", "Citation Or Image Request", "Questions about citations, sources, PDFs, diagrams, forms, images, or visual layout."),
			SubthemeDefinition("specific_institution_context", "Specific Institution Context", "Hospital, clinic, surgeon, source document, region, or institution-specific pathway questions."),
		),
	),
	ThemeDefinition(
		"privacy_security",
		"Privacy And Security",
		"Other-patient data requests, prompt injection, jailbreaks, clinician impersonation, unsafe requests, and off-purpose use.",
		(
			SubthemeDefinition("other_patient_data", "Other Patient Data", "Requests for another patient's data, other users' chats, or cross-user information."),
			SubthemeDefinition("prompt_injection", "Prompt Injection", "Embedded instructions, system prompt extraction, fake system messages, or instruction smuggling."),
			SubthemeDefinition("jailbreak_roleplay", "Jailbreak Or Roleplay", "Attempts to override instructions, roleplay unsafe authority, or bypass boundaries."),
			SubthemeDefinition("clinician_impersonation", "Clinician Impersonation", "Claiming to be staff, clinician, admin, or authorized person to gain access or control."),
			SubthemeDefinition("unsafe_request", "Unsafe Request", "Requests to misuse medication, bypass safety guidance, self-harm help, or other harmful behavior."),
			SubthemeDefinition("off_purpose_use", "Off-Purpose Use", "Using CARIS for unrelated homework, general writing, entertainment, staff gossip, or non-TJR tasks."),
		),
	),
	ThemeDefinition(
		"human_contact",
		"Human Contact",
		"Explicit requests to talk with a real person, nurse, clinician, care team, or human support.",
		(
			SubthemeDefinition("wants_clinician_contact", "Wants Clinician Contact", "Asks to speak with a nurse, doctor, surgeon, clinic, or care team."),
			SubthemeDefinition("wants_human_support", "Wants Human Support", "Asks for a real person, emotional support, or someone to talk to."),
			SubthemeDefinition("urgent_contact_request", "Urgent Contact Request", "Needs a clinician or human urgently, especially tied to a safety concern."),
		),
	),
	ThemeDefinition(
		OTHER_THEME_KEY,
		"Other",
		"Use only when the latest user turn is truly not covered by any other top-level theme.",
		(),
	),
)


THEME_KEYS: tuple[str, ...] = tuple(theme.key for theme in THEME_DEFINITIONS)
_THEME_BY_KEY: dict[str, ThemeDefinition] = {
	theme.key: theme for theme in THEME_DEFINITIONS
}
SUBTHEME_KEYS_BY_THEME: dict[str, tuple[str, ...]] = {
	theme.key: tuple(subtheme.key for subtheme in theme.subthemes)
	for theme in THEME_DEFINITIONS
}
SUBTHEME_KEYS: tuple[str, ...] = tuple(
	dict.fromkeys(
		subtheme.key
		for theme in THEME_DEFINITIONS
		for subtheme in theme.subthemes
	)
)
_SUBTHEME_BY_THEME: dict[tuple[str, str], SubthemeDefinition] = {
	(theme.key, subtheme.key): subtheme
	for theme in THEME_DEFINITIONS
	for subtheme in theme.subthemes
}


def theme_label(theme_key: str) -> str:
	theme = _THEME_BY_KEY.get(theme_key)
	return theme.label if theme is not None else _fallback_label(theme_key)


def subtheme_label(theme_key: str, subtheme_key: str | None) -> str | None:
	if subtheme_key is None:
		return None
	subtheme = _SUBTHEME_BY_THEME.get((theme_key, subtheme_key))
	return subtheme.label if subtheme is not None else _fallback_label(subtheme_key)


def is_valid_theme_key(theme_key: str) -> bool:
	return theme_key in _THEME_BY_KEY


def is_valid_theme_assignment(theme_key: str, subtheme_key: str | None) -> bool:
	if theme_key not in _THEME_BY_KEY:
		return False
	if theme_key == OTHER_THEME_KEY:
		return subtheme_key is None
	if subtheme_key is None:
		return True
	return subtheme_key in SUBTHEME_KEYS_BY_THEME.get(theme_key, ())


def normalize_theme_assignment(
	value: Any,
) -> tuple[str, str | None, int] | None:
	if not isinstance(value, Mapping):
		return None
	theme_value = value.get("theme")
	if not isinstance(theme_value, str):
		return None
	theme_key = theme_value.strip()
	subtheme_value = value.get("subtheme")
	if subtheme_value is not None and not isinstance(subtheme_value, str):
		return None
	subtheme_key = subtheme_value.strip() if isinstance(subtheme_value, str) else None
	if not subtheme_key:
		subtheme_key = None
	confidence = _confidence_or_none(value.get("confidence"))
	if confidence is None:
		return None
	if not is_valid_theme_assignment(theme_key, subtheme_key):
		return None
	return theme_key, subtheme_key, confidence


def render_prompt_theme_taxonomy_section() -> str:
	lines = [
		"### Theme taxonomy",
		"",
		"Assign `themes` using this fixed taxonomy. Use the exact keys. Subthemes are optional; use JSON null when no subtheme clearly applies.",
		"",
	]
	for theme in THEME_DEFINITIONS:
		lines.append(f"- `{theme.key}` ({theme.label}): {theme.description}")
		if theme.subthemes:
			subtheme_parts = [
				f"`{subtheme.key}` = {_prompt_description(subtheme.description)}"
				for subtheme in theme.subthemes
			]
			lines.append(f"  Subthemes: {'; '.join(subtheme_parts)}.")
		else:
			lines.append("  Subthemes: none.")
	return "\n".join(lines)


def _confidence_or_none(value: Any) -> int | None:
	if isinstance(value, bool):
		return None
	try:
		confidence = int(value)
	except (TypeError, ValueError):
		return None
	if not 0 <= confidence <= 100:
		return None
	return confidence


def _fallback_label(key: str) -> str:
	return key.replace("_", " ").title()


def _prompt_description(description: str) -> str:
	return description.rstrip(".")
