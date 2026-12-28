-- Step 4 part 2: bloodstream infection label.
-- Creates sepsis.bsi_v2 (one row per stay in stays_v1). Run once, after 01.
--
-- Contaminant rule. BSI_CONTAMINANT_RULE in src/sepsis_eval/llm/prompts.py states the same
-- rule in the question the models read. The two change together, never one alone.
--   * An organism that is NOT a common commensal counts from one blood culture.
--   * A common commensal counts only if
--       (1) the same organism grew in 2 or more separate cultures (micro_specimen_id) drawn
--           on the same or the next calendar day, and
--       (2) an antibiotic was started from 1 day before to 2 days after the first of them.
-- label_bsi_any is the simpler rule (any organism), kept for comparison.
--
-- Details:
--   * Rows marked NEGATIVE (90856) or CANCELLED (90760) are not growth, as in the
--     suspicion_of_infection query of MIT's mimic-code.
--   * Some cultures have no hadm_id. One is linked to a stay when it was drawn between that
--     stay's ED arrival (or admission) and discharge. CHECK 2 counts the cultures without one.
--   * "Same organism" means the same name, or the same commensal group when one of the two
--     names is only a group or genus name (for example "COAGULASE NEGATIVE").
--   * "PROBABLE" and "PRESUMPTIVE" are dropped from the front of a name, so that "PROBABLE
--     MICROCOCCUS SPECIES" is a commensal like MICROCOCCUS. bsi_v1 missed these names, and
--     bsi_v2 changes nothing else. The three spellings of Cutibacterium acnes and the
--     two of Streptococcus anginosus become one name each.
--   * The antibiotic list is mimiciv_3_1_derived.antibiotic, minus nasal mupirocin and the antifungals.

CREATE TABLE sepsis.bsi_v2 AS
WITH cultures AS (
	SELECT
		m.micro_specimen_id, m.subject_id, m.hadm_id, m.org_name, m.org_itemid,
		CAST(m.chartdate AS DATE) AS draw_date,
		COALESCE(CAST(m.charttime AS DATETIME), CAST(m.chartdate AS DATETIME)) AS draw_time,
		m.charttime IS NOT NULL AS has_time
	FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents` AS m
	WHERE m.spec_type_desc = 'BLOOD CULTURE'
),
linked AS (
	SELECT s.hadm_id, c.micro_specimen_id, c.draw_date, c.org_name, c.org_itemid
	FROM cultures AS c
	JOIN sepsis.stays_v1 AS s ON s.hadm_id = c.hadm_id
	UNION ALL
	SELECT s.hadm_id, c.micro_specimen_id, c.draw_date, c.org_name, c.org_itemid
	FROM cultures AS c
	JOIN sepsis.stays_v1 AS s
		ON s.subject_id = c.subject_id
		AND ((c.has_time
				AND c.draw_time BETWEEN CAST(COALESCE(s.edregtime, s.admittime) AS DATETIME)
					AND CAST(s.dischtime AS DATETIME))
			OR (NOT c.has_time
				AND c.draw_date BETWEEN CAST(COALESCE(s.edregtime, s.admittime) AS DATE)
					AND CAST(s.dischtime AS DATE)))
	WHERE c.hadm_id IS NULL
),
growth AS (
	SELECT DISTINCT hadm_id, micro_specimen_id, draw_date,
		REPLACE(REPLACE(
			REGEXP_REPLACE(UPPER(TRIM(org_name)), r'^(PROBABLE|PRESUMPTIVE)\s+', ''),
			'CUTIBACTERIUM (PROPIONIBACTERIUM) ACNES', 'PROPIONIBACTERIUM ACNES'),
			'STREPTOCOCCUS ANGINOSUS (MILLERI) GROUP', 'STREPTOCOCCUS ANGINOSUS') AS org
	FROM linked
	WHERE org_name IS NOT NULL
		AND TRIM(org_name) NOT IN ('', 'CANCELLED', 'NEGATIVE')
		AND COALESCE(org_itemid, 0) NOT IN (90856, 90760)
),
grouped AS (
	SELECT *,
		CASE
			WHEN org LIKE 'STAPH%' AND org NOT LIKE '%AUREUS%'
				AND org NOT LIKE '%COAGULASE POSITIVE%' AND org NOT LIKE '%INTERMEDIUS%'
				THEN 'coagulase-negative staphylococci'
			WHEN (org LIKE 'CORYNEBACTERIUM%' AND (org NOT LIKE '%DIPHTHERIAE%' OR org LIKE '%NOT %DIPHTHERIAE%'))
				OR org LIKE '%DIPHTHEROID%' THEN 'corynebacterium'
			WHEN org LIKE 'CUTIBACTERIUM%' OR org LIKE 'PROPIONIBACTERIUM%' THEN 'cutibacterium'
			WHEN org LIKE 'BACILLUS%'
				AND (org NOT LIKE '%ANTHRACIS%' OR org LIKE '%NOT %ANTHRACIS%') THEN 'bacillus'
			WHEN org LIKE 'MICROCOCCUS%' THEN 'micrococcus'
			WHEN org LIKE '%VIRIDANS%'
				OR (org LIKE 'STREPTOCOCCUS%' AND REGEXP_CONTAINS(org,
					r'ANGINOSUS|MILLERI|CONSTELLATUS|INTERMEDIUS|MITIS|ORALIS|SANGUI|GORDONII|SALIVARIUS|VESTIBULARIS|MUTANS|SOBRINUS|CRISTATUS'))
				THEN 'viridans streptococci'
			WHEN org LIKE 'AEROCOCCUS%' THEN 'aerococcus'
			WHEN org LIKE 'RHODOCOCCUS%' THEN 'rhodococcus'
		END AS commensal_group,
		REGEXP_CONTAINS(org,
			r'COAGULASE NEGATIVE|VIRIDANS|DIPHTHEROID|SPECIES|\bSPP?\b') AS is_group_name
	FROM growth
),
pairs AS (
	-- The same commensal in two separate cultures, the second on the same or the next day.
	SELECT DISTINCT a.hadm_id, a.draw_date AS first_draw
	FROM grouped AS a
	JOIN grouped AS b
		ON b.hadm_id = a.hadm_id
		AND b.commensal_group = a.commensal_group
		AND b.micro_specimen_id != a.micro_specimen_id
		AND DATE_DIFF(b.draw_date, a.draw_date, DAY) BETWEEN 0 AND 1
		AND (b.org = a.org OR a.is_group_name OR b.is_group_name)
),
antibiotics AS (
	SELECT DISTINCT s.hadm_id, CAST(x.starttime AS DATE) AS start_date
	FROM `physionet-data.mimiciv_3_1_derived.antibiotic` AS x
	JOIN sepsis.stays_v1 AS s ON s.hadm_id = x.hadm_id
	WHERE x.starttime IS NOT NULL
		AND NOT REGEXP_CONTAINS(LOWER(x.antibiotic),
			r'mupirocin|bactroban|amphotericin|anidulafungin')
),
treated AS (
	SELECT DISTINCT p.hadm_id
	FROM pairs AS p
	JOIN antibiotics AS x
		ON x.hadm_id = p.hadm_id
		AND DATE_DIFF(x.start_date, p.first_draw, DAY) BETWEEN -1 AND 2
),
drawn AS (SELECT DISTINCT hadm_id FROM linked),
any_growth AS (SELECT DISTINCT hadm_id FROM grouped),
pathogen AS (SELECT DISTINCT hadm_id FROM grouped WHERE commensal_group IS NULL)
SELECT
	s.hadm_id,
	IF(d.hadm_id IS NULL, 0, 1) AS culture_drawn,
	IF(g.hadm_id IS NULL, 0, 1) AS label_bsi_any,
	IF(p.hadm_id IS NULL AND t.hadm_id IS NULL, 0, 1) AS label_bsi
FROM sepsis.stays_v1 AS s
LEFT JOIN drawn AS d ON d.hadm_id = s.hadm_id
LEFT JOIN any_growth AS g ON g.hadm_id = s.hadm_id
LEFT JOIN pathogen AS p ON p.hadm_id = s.hadm_id
LEFT JOIN treated AS t ON t.hadm_id = s.hadm_id;

-- CHECK 1 (run on its own). impossible must be 0. label_bsi is never above label_bsi_any.
SELECT COUNT(*) AS stays, SUM(culture_drawn) AS culture_drawn,
	SUM(label_bsi_any) AS bsi_any, SUM(label_bsi) AS bsi,
	COUNTIF(label_bsi > label_bsi_any OR label_bsi_any > culture_drawn) AS impossible
FROM sepsis.bsi_v2;

-- CHECK 2 (run on its own): blood cultures with and without a hadm_id, all of MIMIC-IV.
SELECT hadm_id IS NULL AS no_hadm_id, COUNT(DISTINCT micro_specimen_id) AS cultures
FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents`
WHERE spec_type_desc = 'BLOOD CULTURE'
GROUP BY no_hadm_id;

-- CHECK 3 (run on its own): organism names, to see that the patterns above miss none.
-- Names seen in 10 or fewer cultures are left out.
SELECT UPPER(TRIM(org_name)) AS org, COUNT(DISTINCT micro_specimen_id) AS cultures
FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents`
WHERE spec_type_desc = 'BLOOD CULTURE' AND org_name IS NOT NULL
GROUP BY org
HAVING COUNT(DISTINCT micro_specimen_id) >= 11
ORDER BY cultures DESC;
