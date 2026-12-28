-- All cohort checks in one table. Totals only: a count of 1 to 10 shows as "<11".
WITH one_stay AS (
	SELECT * FROM sepsis.cohort_v2
	QUALIFY ROW_NUMBER() OVER (
		PARTITION BY subject_id
		ORDER BY FARM_FINGERPRINT(CONCAT('2027:', CAST(hadm_id AS STRING))), hadm_id) = 1
),
counts AS (
	SELECT 1 AS row_no, 'all hospital stays' AS item, COUNT(*) AS n
	FROM `physionet-data.mimiciv_3_1_hosp.admissions`
	UNION ALL
	SELECT 2, 'stays with a discharge summary', COUNT(DISTINCT a.hadm_id)
	FROM `physionet-data.mimiciv_3_1_hosp.admissions` AS a
	JOIN `physionet-data.mimiciv_note.discharge` AS d
		ON d.hadm_id = a.hadm_id AND d.subject_id = a.subject_id
	WHERE d.note_type = 'DS' AND TRIM(d.text) != ''
	UNION ALL SELECT 3, 'adult stays (stays_v1)', COUNT(*) FROM sepsis.stays_v1
	UNION ALL SELECT 4, 'cohort_v2 rows', COUNT(*) FROM sepsis.cohort_v2
	UNION ALL SELECT 5, 'cohort_v2 distinct stays', COUNT(DISTINCT hadm_id) FROM sepsis.cohort_v2
	UNION ALL SELECT 6, 'cohort_v2 patients', COUNT(DISTINCT subject_id) FROM sepsis.cohort_v2
	UNION ALL SELECT 7, 'youngest age', MIN(age) FROM sepsis.cohort_v2
	UNION ALL SELECT 8, 'blood culture drawn', SUM(culture_drawn) FROM sepsis.cohort_v2
	UNION ALL SELECT 9, 'BSI, any organism', SUM(label_bsi_any) FROM sepsis.cohort_v2
	UNION ALL SELECT 10, 'BSI, contaminant rule', SUM(label_bsi) FROM sepsis.cohort_v2
	UNION ALL SELECT 11, 'sepsis', SUM(label_sepsis) FROM sepsis.cohort_v2
	UNION ALL SELECT 12, 'septic shock', SUM(label_septic_shock) FROM sepsis.cohort_v2
	UNION ALL SELECT 13, 'died in hospital', SUM(label_death) FROM sepsis.cohort_v2
	UNION ALL SELECT 14, 'died, sepsis code', COUNTIF(label_death = 1 AND label_sepsis = 1)
	FROM sepsis.cohort_v2
	UNION ALL SELECT 15, 'must be 0: shock without sepsis',
		COUNTIF(label_septic_shock = 1 AND label_sepsis = 0) FROM sepsis.cohort_v2
	UNION ALL SELECT 16, 'must be 0: impossible BSI flags',
		COUNTIF(label_bsi > label_bsi_any OR label_bsi_any > culture_drawn) FROM sepsis.cohort_v2
	UNION ALL SELECT 17, 'stays with no diagnosis codes', COUNTIF(has_icd_codes = 0)
	FROM sepsis.icd_v1
	UNION ALL SELECT 18, 'death flag and death time disagree',
		COUNTIF(label_death != has_deathtime) FROM sepsis.death_v1
	UNION ALL SELECT 19, 'death flag and discharge location disagree',
		COUNTIF(label_death != discharged_died) FROM sepsis.death_v1
	UNION ALL SELECT 20, 'blood cultures with a stay id',
		COUNT(DISTINCT IF(hadm_id IS NOT NULL, micro_specimen_id, NULL))
	FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents`
	WHERE spec_type_desc = 'BLOOD CULTURE'
	UNION ALL SELECT 21, 'blood cultures with no stay id',
		COUNT(DISTINCT IF(hadm_id IS NULL, micro_specimen_id, NULL))
	FROM `physionet-data.mimiciv_3_1_hosp.microbiologyevents`
	WHERE spec_type_desc = 'BLOOD CULTURE'
	UNION ALL SELECT 22, 'one stay per patient: BSI', SUM(label_bsi) FROM one_stay
	UNION ALL SELECT 23, 'one stay per patient: sepsis', SUM(label_sepsis) FROM one_stay
	UNION ALL SELECT 24, 'one stay per patient: septic shock', SUM(label_septic_shock) FROM one_stay
	UNION ALL SELECT 25, 'one stay per patient: died', SUM(label_death) FROM one_stay
)
SELECT row_no, item, IF(n BETWEEN 1 AND 10, '<11', CAST(n AS STRING)) AS total
FROM counts
ORDER BY row_no;
