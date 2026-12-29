-- Totals for docs/data_report.md. Reads sepsis.cohort_v2 only and changes nothing.
WITH c AS (
	SELECT *, LENGTH(note_text) AS note_chars FROM sepsis.cohort_v2
),
parts AS (
	SELECT 'sex' AS section, COALESCE(sex, 'missing') AS item, COUNT(*) AS n FROM c GROUP BY item
	UNION ALL
	SELECT 'age group', age_group, COUNT(*) FROM c GROUP BY age_group
	UNION ALL
	SELECT 'race, grouped',
		CASE
			WHEN race IS NULL OR UPPER(race) IN ('UNKNOWN', 'UNABLE TO OBTAIN',
				'PATIENT DECLINED TO ANSWER') THEN 'missing or unknown'
			WHEN UPPER(race) LIKE 'WHITE%' OR UPPER(race) = 'PORTUGUESE' THEN 'White'
			WHEN UPPER(race) LIKE 'BLACK%' THEN 'Black'
			WHEN UPPER(race) LIKE 'HISPANIC%' OR UPPER(race) = 'SOUTH AMERICAN'
				THEN 'Hispanic or Latino'
			WHEN UPPER(race) LIKE 'ASIAN%' THEN 'Asian'
			ELSE 'Other'
		END AS item, COUNT(*)
	FROM c GROUP BY item
	UNION ALL
	SELECT 'insurance', COALESCE(insurance, 'missing') AS item, COUNT(*) FROM c GROUP BY item
	UNION ALL
	SELECT 'admission type', COALESCE(admission_type, 'missing') AS item, COUNT(*)
	FROM c GROUP BY item
	UNION ALL
	SELECT 'death after discharge', 'died within 30 days', SUM(died_within_30d_after) FROM c
	UNION ALL
	SELECT 'note length', 'under 1,000 characters', COUNTIF(note_chars < 1000) FROM c
	UNION ALL
	SELECT 'note length', 'over 60,000 characters', COUNTIF(note_chars > 60000) FROM c
),
lengths AS (
	SELECT APPROX_QUANTILES(note_chars, 4) AS q FROM c
)
SELECT section, item, n AS total FROM parts
UNION ALL SELECT 'note length', 'characters, 25th percentile', q[OFFSET(1)] FROM lengths
UNION ALL SELECT 'note length', 'characters, median', q[OFFSET(2)] FROM lengths
UNION ALL SELECT 'note length', 'characters, 75th percentile', q[OFFSET(3)] FROM lengths
ORDER BY section, item;
