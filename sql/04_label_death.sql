-- Step 4 part 4: in-hospital death label.
-- Creates sepsis.death_v1 (one row per stay in stays_v1). Run once, after 01.
-- label_death is admissions.hospital_expire_flag. MIMIC has no cause of death, so the split
-- in 05 is "died with a sepsis code" or "died without one", never "died of sepsis".

CREATE TABLE sepsis.death_v1 AS
SELECT
	s.hadm_id,
	IF(a.hospital_expire_flag = 1, 1, 0) AS label_death,
	IF(a.deathtime IS NOT NULL, 1, 0) AS has_deathtime,
	IF(a.discharge_location = 'DIED', 1, 0) AS discharged_died,
	-- After discharge only. Context for the EDA, not an outcome.
	IF(COALESCE(a.hospital_expire_flag, 0) = 0
		AND DATE_DIFF(CAST(p.dod AS DATE), CAST(a.dischtime AS DATE), DAY) BETWEEN 0 AND 30, 1, 0)
		AS died_within_30d_after
FROM sepsis.stays_v1 AS s
JOIN `physionet-data.mimiciv_3_1_hosp.admissions` AS a ON a.hadm_id = s.hadm_id
JOIN `physionet-data.mimiciv_3_1_hosp.patients` AS p ON p.subject_id = a.subject_id;

-- CHECK (run on its own). The two "disagree" counts should be small. Report 1 to 10 as "<11".
SELECT COUNT(*) AS stays, SUM(label_death) AS died_in_hospital,
	COUNTIF(label_death != has_deathtime) AS disagree_deathtime,
	COUNTIF(label_death != discharged_died) AS disagree_discharge_location
FROM sepsis.death_v1;
