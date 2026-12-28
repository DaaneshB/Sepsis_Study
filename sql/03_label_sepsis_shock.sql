-- Step 4 part 3: sepsis and septic shock labels, from the discharge diagnosis codes.
-- Creates sepsis.icd_v1 (one row per stay in stays_v1). Run once, after 01.
-- Sepsis: ICD-9 038*, 99591, 99592, 78552. ICD-10 A40*, A41*, R6520, R6521.
-- Septic shock: ICD-9 78552. ICD-10 R6521. Codes have no dots.

CREATE TABLE sepsis.icd_v1 AS
WITH flags AS (
	SELECT
		hadm_id,
		MAX(IF(
			(icd_version = 9 AND (TRIM(icd_code) LIKE '038%'
				OR TRIM(icd_code) IN ('99591', '99592', '78552')))
			OR (icd_version = 10 AND (TRIM(icd_code) LIKE 'A40%' OR TRIM(icd_code) LIKE 'A41%'
				OR TRIM(icd_code) IN ('R6520', 'R6521'))), 1, 0)) AS sepsis,
		MAX(IF(
			(icd_version = 9 AND TRIM(icd_code) = '78552')
			OR (icd_version = 10 AND TRIM(icd_code) = 'R6521'), 1, 0)) AS shock
	FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
	GROUP BY hadm_id
)
SELECT
	s.hadm_id,
	IF(f.hadm_id IS NULL, 0, 1) AS has_icd_codes,
	COALESCE(f.sepsis, 0) AS label_sepsis,
	COALESCE(f.shock, 0) AS label_septic_shock
FROM sepsis.stays_v1 AS s
LEFT JOIN flags AS f ON f.hadm_id = s.hadm_id;

-- CHECK (run on its own). shock_without_sepsis must be 0.
-- If no_icd_codes is 1 to 10, report it as "<11".
SELECT COUNT(*) AS stays, SUM(label_sepsis) AS sepsis, SUM(label_septic_shock) AS septic_shock,
	COUNTIF(label_septic_shock = 1 AND label_sepsis = 0) AS shock_without_sepsis,
	COUNTIF(has_icd_codes = 0) AS no_icd_codes
FROM sepsis.icd_v1;
