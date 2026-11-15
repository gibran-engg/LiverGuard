-- Blood-test cleaning (SQLite). Raw tables are loaded by scripts/clean_blood.py
-- hcv_raw(id, Category, Age, Sex, ALB, ALP, ALT, AST, BIL, CHE, CHOL, CREA, GGT, PROT)  (all TEXT, 'NA' for missing)

DROP TABLE IF EXISTS blood_clean;
DROP TABLE IF EXISTS blood_excluded;

-- 1. Rows we keep: Normal / Hepatitis / Cirrhosis only, plausible ranges.
--    Missing values ('NA') become NULL and are KEPT (classes are tiny); impute later inside CV folds.
CREATE TABLE blood_clean AS
SELECT
  CAST(id AS INTEGER) AS record_id,
  CASE substr(Category,1,2) WHEN '0=' THEN 'Normal' WHEN '1=' THEN 'Hepatitis' WHEN '3=' THEN 'Cirrhosis' END AS label,
  CAST(Age AS INTEGER) AS age,
  CASE lower(Sex) WHEN 'm' THEN 1 WHEN 'f' THEN 0 END AS sex_male,
  CAST(NULLIF(ALB,'NA')  AS REAL) AS alb,  CAST(NULLIF(ALP,'NA')  AS REAL) AS alp,
  CAST(NULLIF(ALT,'NA')  AS REAL) AS alt,  CAST(NULLIF(AST,'NA')  AS REAL) AS ast,
  CAST(NULLIF(BIL,'NA')  AS REAL) AS bil,  CAST(NULLIF(CHE,'NA')  AS REAL) AS che,
  CAST(NULLIF(CHOL,'NA') AS REAL) AS chol, CAST(NULLIF(CREA,'NA') AS REAL) AS crea,
  CAST(NULLIF(GGT,'NA')  AS REAL) AS ggt,  CAST(NULLIF(PROT,'NA') AS REAL) AS prot,
  (ALB='NA')+(ALP='NA')+(ALT='NA')+(AST='NA')+(BIL='NA')+(CHE='NA')+(CHOL='NA')+(CREA='NA')+(GGT='NA')+(PROT='NA') AS n_missing
FROM hcv_raw
WHERE substr(Category,1,2) IN ('0=','1=','3=')      -- drops '0s=suspect' (7) and '2=Fibrosis' (21)
  AND CAST(Age AS INTEGER) BETWEEN 18 AND 100
  AND (ALB='NA'  OR CAST(ALB AS REAL)  BETWEEN 5 AND 80)
  AND (ALP='NA'  OR CAST(ALP AS REAL)  BETWEEN 5 AND 1500)
  AND (ALT='NA'  OR CAST(ALT AS REAL)  BETWEEN 0.5 AND 2000)
  AND (AST='NA'  OR CAST(AST AS REAL)  BETWEEN 1 AND 2000)
  AND (BIL='NA'  OR CAST(BIL AS REAL)  BETWEEN 0 AND 600)
  AND (PROT='NA' OR CAST(PROT AS REAL) BETWEEN 20 AND 120);

-- 2. Keep an audit trail of everything dropped and why.
CREATE TABLE blood_excluded AS
SELECT id, Category,
  CASE WHEN substr(Category,1,2) NOT IN ('0=','1=','3=') THEN 'class_not_in_scope'
       ELSE 'out_of_range' END AS reason
FROM hcv_raw
WHERE CAST(id AS INTEGER) NOT IN (SELECT record_id FROM blood_clean);

-- 3. Exact duplicate check (same label + all measurements)
DROP VIEW IF EXISTS blood_dupes;
CREATE VIEW blood_dupes AS
SELECT label,age,sex_male,alb,alp,alt,ast,bil,che,chol,crea,ggt,prot,COUNT(*) n
FROM blood_clean GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13 HAVING n>1;

-- ILPD: binary (liver patient vs not). Not class specific -> kept separate, optional.
DROP TABLE IF EXISTS ilpd_clean;
CREATE TABLE ilpd_clean AS
SELECT DISTINCT                                   -- DISTINCT removes exact duplicate rows
  CAST(age AS INTEGER) age, CASE gender WHEN 'Male' THEN 1 ELSE 0 END sex_male,
  CAST(tb AS REAL) tb, CAST(db AS REAL) db, CAST(alkphos AS REAL) alkphos,
  CAST(sgpt AS REAL) sgpt, CAST(sgot AS REAL) sgot, CAST(tp AS REAL) tp,
  CAST(alb AS REAL) alb, CAST(ag AS REAL) ag_ratio,
  CASE CAST(label AS INTEGER) WHEN 1 THEN 'LiverPatient' WHEN 2 THEN 'NonLiver' END AS label
FROM ilpd_raw
WHERE ag NOT IN ('','NA') AND CAST(label AS INTEGER) IN (1,2);
