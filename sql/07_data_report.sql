-- Totals for docs/data_report.md. Reads sepsis.cohort_v2 only and changes nothing.
-- A count of 1 to 10 shows as "<11". The groups in a section add up to the whole cohort, so when
-- a section has such a count, its smallest other group shows as "withheld" too. Otherwise the
-- hidden count could be worked out by subtraction.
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
ranked AS (
	SELECT section, item, n,
		section IN ('sex', 'age group', 'race, grouped', 'insurance', 'admission type')
			AND COUNTIF(n BETWEEN 1 AND 10) OVER (PARTITION BY section) > 0 AS protect,
		ROW_NUMBER() OVER (PARTITION BY section, n > 10 ORDER BY n, item) AS size_rank
	FROM parts
),
lengths AS (
	SELECT APPROX_QUANTILES(note_chars, 4) AS q FROM c
)
SELECT section, item,
	CASE
		WHEN n BETWEEN 1 AND 10 THEN '<11'
		WHEN protect AND n > 10 AND size_rank = 1 THEN 'withheld'
		ELSE CAST(n AS STRING)
	END AS total
FROM ranked
UNION ALL SELECT 'note length', 'characters, 25th percentile', CAST(q[OFFSET(1)] AS STRING) FROM lengths
UNION ALL SELECT 'note length', 'characters, median', CAST(q[OFFSET(2)] AS STRING) FROM lengths
UNION ALL SELECT 'note length', 'characters, 75th percentile', CAST(q[OFFSET(3)] AS STRING) FROM lengths
ORDER BY section, item;
