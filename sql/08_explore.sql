-- Step 5: counts that describe the notes, for docs/notes_report.md. Changes nothing.
-- Reads sepsis.cohort_v2 and sepsis.icd_v1, hosp.services, hosp.admissions, and the two
-- mimiciv_note tables.
--
-- These are raw counts, and some are 1 to 10. STEP = "explore" in the notebook hides those before
-- it shows a table (src/sepsis_eval/explore/tables.py), so run this file from the notebook only.
--
-- One row per number: part (which table), grp and item (which row), metric (which column).

WITH first_service AS (
	SELECT hadm_id, curr_service AS service
	FROM `physionet-data.mimiciv_3_1_hosp.services`
	WHERE hadm_id IS NOT NULL
	QUALIFY ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY transfertime, curr_service) = 1
),
joined AS (
	SELECT
		c.*,
		COALESCE(f.service, 'none recorded') AS service,
		COUNT(*) OVER (PARTITION BY COALESCE(f.service, 'none recorded')) AS service_stays
	FROM sepsis.cohort_v2 AS c
	LEFT JOIN first_service AS f ON f.hadm_id = c.hadm_id
),
notes AS (
	SELECT
		label_bsi, label_sepsis, label_septic_shock, label_death, age_group,
		COALESCE(sex, 'missing') AS sex,
		COALESCE(insurance, 'missing') AS insurance,
		-- The same groups as in 07_data_report.sql.
		CASE
			WHEN race IS NULL OR UPPER(race) IN ('UNKNOWN', 'UNABLE TO OBTAIN',
				'PATIENT DECLINED TO ANSWER') THEN 'missing or unknown'
			WHEN UPPER(race) LIKE 'WHITE%' OR UPPER(race) = 'PORTUGUESE' THEN 'White'
			WHEN UPPER(race) LIKE 'BLACK%' THEN 'Black'
			WHEN UPPER(race) LIKE 'HISPANIC%' OR UPPER(race) = 'SOUTH AMERICAN'
				THEN 'Hispanic or Latino'
			WHEN UPPER(race) LIKE 'ASIAN%' THEN 'Asian'
			ELSE 'Other'
		END AS race,
		IF(service_stays < 1000, 'services under 1,000 stays', service) AS service,
		ARRAY_LENGTH(REGEXP_EXTRACT_ALL(note_text, r'\S+')) AS words,
		-- A heading: a line that starts with a capital letter and has a colon within 50 characters.
		ARRAY_LENGTH(REGEXP_EXTRACT_ALL(note_text, r'(?m)^[ \t]*[A-Z][A-Za-z /&-]{2,48}:')) AS headings,
		IF(REGEXP_CONTAINS(note_text, r'(?i)hospital course'), 1, 0) AS has_course,
		IF(REGEXP_CONTAINS(note_text, r'(?i)discharge diagnos[ei]s'), 1, 0) AS has_diagnosis,
		IF(REGEXP_CONTAINS(note_text, r'(?i)\bsepsis\b'), 1, 0) AS says_sepsis,
		IF(REGEXP_CONTAINS(note_text, r'(?i)\bseptic shock\b'), 1, 0) AS says_shock,
		IF(REGEXP_CONTAINS(note_text, r'(?i)\b(bacteremia|bacteremic|blood ?stream infection)\b'), 1, 0)
			AS says_bsi,
		IF(REGEXP_CONTAINS(note_text, r'(?i)\b(expired|deceased|passed away|time of death)\b'), 1, 0)
			AS says_death
	FROM joined
),
outcomes AS (
	SELECT 'outcomes' AS part, g.grp, g.item, m.metric, SUM(m.v) AS value
	FROM notes
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<grp STRING, item STRING>>[
			('All', 'All stays'), ('Age', age_group), ('Sex', sex),
			('Race', race), ('Insurance', insurance), ('First service', service)
		]) AS g
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<metric STRING, v INT64>>[
			('stays', 1), ('bsi', label_bsi), ('sepsis', label_sepsis),
			('septic_shock', label_septic_shock), ('death', label_death)
		]) AS m
	GROUP BY g.grp, g.item, m.metric
),
giveaways AS (
	SELECT 'giveaways' AS part, w.outcome AS grp, IF(w.label = 1, 'positive', 'negative') AS item,
		m.metric, SUM(m.v) AS value
	FROM notes
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<outcome STRING, label INT64, says INT64>>[
			('bsi', label_bsi, says_bsi),
			('sepsis', label_sepsis, says_sepsis),
			('septic_shock', label_septic_shock, says_shock),
			('death', label_death, says_death)
		]) AS w
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<metric STRING, v INT64>>[('notes', 1), ('says_it', w.says)]) AS m
	GROUP BY grp, item, m.metric
),
histogram AS (
	SELECT 'histogram' AS part, 'words' AS grp,
		CAST(LEAST(DIV(words, 250) * 250, 5000) AS STRING) AS item, 'notes' AS metric,
		COUNT(*) AS value
	FROM notes GROUP BY item
),
by_service AS (
	SELECT item, COUNT(*) AS n, APPROX_QUANTILES(words, 100) AS w,
		APPROX_QUANTILES(headings, 100) AS h, SUM(has_course) AS course, SUM(has_diagnosis) AS diagnosis
	FROM notes CROSS JOIN UNNEST(['All stays', service]) AS item
	GROUP BY item
),
length_rows AS (
	SELECT 'length' AS part, 'First service' AS grp, item, m.metric, m.v AS value
	FROM by_service
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<metric STRING, v INT64>>[
			('notes', n), ('words_p25', w[OFFSET(25)]),
			('words_median', w[OFFSET(50)]), ('words_p75', w[OFFSET(75)]),
			('headings_median', h[OFFSET(50)]), ('has_course', course),
			('has_diagnosis', diagnosis)
		]) AS m
),
quality AS (
	SELECT 'quality' AS part, 'Cohort' AS grp, m.item, 'n' AS metric, SUM(m.v) AS value
	FROM sepsis.cohort_v2
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<item STRING, v INT64>>[
			('Age missing', IF(age IS NULL, 1, 0)),
			('Sex missing', IF(sex IS NULL, 1, 0)),
			('Race missing', IF(race IS NULL, 1, 0)),
			('Insurance missing', IF(insurance IS NULL, 1, 0)),
			('Admission type missing', IF(admission_type IS NULL, 1, 0)),
			('A label is missing', IF(label_bsi IS NULL OR label_sepsis IS NULL
				OR label_septic_shock IS NULL OR label_death IS NULL, 1, 0)),
			('No blood culture, so negative for bloodstream infection', 1 - culture_drawn)
		]) AS m
	GROUP BY m.item
	UNION ALL
	SELECT 'quality', 'Cohort', 'No diagnosis codes, so negative for sepsis', 'n',
		COUNTIF(has_icd_codes = 0) FROM sepsis.icd_v1
	UNION ALL
	SELECT 'quality', 'Cohort', m.item, 'n', SUM(m.v)
	FROM notes
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<item STRING, v INT64>>[
			('Very short note, under 100 words', IF(words < 100, 1, 0)),
			('Very long note, 5,000 words or more', IF(words >= 5000, 1, 0))
		]) AS m
	GROUP BY m.item
	UNION ALL
	SELECT 'quality', 'All discharge notes', m.item, 'n', SUM(m.v)
	FROM `physionet-data.mimiciv_note.discharge` AS d
	LEFT JOIN `physionet-data.mimiciv_3_1_hosp.admissions` AS a ON a.hadm_id = d.hadm_id
	CROSS JOIN
		UNNEST(ARRAY<STRUCT<item STRING, v INT64>>[
			('Empty', IF(d.text IS NULL OR TRIM(d.text) = '', 1, 0)),
			('No stay id', IF(d.hadm_id IS NULL, 1, 0)),
			('Stay not in MIMIC-IV 3.1', IF(d.hadm_id IS NOT NULL AND a.hadm_id IS NULL, 1, 0))
		]) AS m
	GROUP BY m.item
),
note_types AS (
	SELECT 'note_types' AS part, 'Discharge' AS grp, 'All of MIMIC-IV-Note' AS item, 'notes' AS metric,
		COUNT(*) AS value
	FROM `physionet-data.mimiciv_note.discharge`
	UNION ALL
	SELECT 'note_types', 'Radiology', 'All of MIMIC-IV-Note', 'notes', COUNT(*)
	FROM `physionet-data.mimiciv_note.radiology`
	UNION ALL
	SELECT 'note_types', 'Discharge', 'Used in the cohort', 'notes', COUNT(*) FROM sepsis.cohort_v2
	UNION ALL
	SELECT 'note_types', 'Radiology', 'Same stays as the cohort, not used', 'notes', COUNT(*)
	FROM `physionet-data.mimiciv_note.radiology` AS r
	JOIN sepsis.cohort_v2 AS c ON c.hadm_id = r.hadm_id
)
SELECT part, grp, item, metric, value FROM outcomes
UNION ALL SELECT part, grp, item, metric, value FROM giveaways
UNION ALL SELECT part, grp, item, metric, value FROM histogram
UNION ALL SELECT part, grp, item, metric, value FROM length_rows
UNION ALL SELECT part, grp, item, metric, value FROM quality
UNION ALL SELECT part, grp, item, metric, value FROM note_types
ORDER BY part, grp, item, metric;
