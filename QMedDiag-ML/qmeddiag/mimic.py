"""Configurable 24-hour MIMIC-IV v2.2 cohort extraction.

Uses raw PostgreSQL events with chart/store time bounds and MIT-LCP Charlson
concept for PRIOR completed admissions only. The full paper item dictionary
was not supplied; the explicit defaults below are proposed reproducible choices.
Audit item labels/units before conducting publication experiments.
"""
from pathlib import Path
import csv,json,os,re

# name -> (itemids, lower plausible bound, upper plausible bound). No label is used.
VITALS={
'heart_rate':([220045],1,300),'sbp':([220179,220050,225309],1,400),
'dbp':([220180,220051,225310],1,300),'mbp':([220052,220181,225312],1,300),
'respiratory_rate':([220210,224690],1,100),'temperature_c':([223761,223762],25,45),
'spo2':([220277],1,100),'fio2_percent':([223835],20,100),
'glucose_chart':([225664,220621,226537],1,1500),'peep':([220339,224700],0,50),
'oxygen_flow':([223834],0,100),'end_tidal_co2':([228640],0,150),
'gcs_eye':([220739],1,4),'gcs_verbal':([223900],1,5),'gcs_motor':([223901],1,6)}
# GCS total computed from simultaneous valid components; urine uses documented output item IDs.
VITAL_NAMES=list(VITALS)+['gcs_total','urine_output']
URINE_IDS=[226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489]
LABS={
'lactate':([50813],0,40),'creatinine':([50912],0,50),'bun':([51006],0,350),
'sodium':([50983],90,220),'potassium':([50971],1,15),'chloride':([50902],50,200),
'bicarbonate':([50882],0,80),'anion_gap':([50868],-10,100),'glucose':([50931],1,2000),
'hemoglobin':([51222],0,30),'hematocrit':([51221],0,85),'wbc':([51301],0,500),
'platelets':([51265],0,2500),'bilirubin_total':([50885],0,100),'inr':([51237],0,30),
'pt':([51274],0,200),'ptt':([51275],0,250),'alt':([50861],0,50000),'ast':([50878],0,50000),
'albumin':([50862],0,10),'ph':([50820],6,8.5),'pao2':([50821],0,800),'paco2':([50818],0,300),
'calcium_total':([50893],0,30),'magnesium':([50960],0,20),'phosphate':([50970],0,40),
'alkaline_phosphatase':([50863],0,10000),'bilirubin_direct':([50883],0,100),
'bilirubin_indirect':([50884],0,100),'total_protein':([50976],0,20),'globulin':([50930],0,20),
'ldh':([50954],0,50000),'ck':([50910],0,1000000),'ck_mb':([50911],0,5000),
'amylase':([50867],0,30000),'lipase':([50956],0,30000),'ggt':([50927],0,30000),
'rbc':([51279],0,15),'mcv':([51250],20,200),'mch':([51248],0,100),'mchc':([51249],0,100),
'rdw':([51277],0,80),'neutrophils_percent':([51256],0,100),'lymphocytes_percent':([51244],0,100),
'fibrinogen':([51214],0,2000),'ionized_calcium':([50808],0,5)}
CHARLSON=['myocardial_infarct','congestive_heart_failure','peripheral_vascular_disease','cerebrovascular_disease','dementia','chronic_pulmonary_disease','rheumatic_disease','peptic_ulcer_disease','mild_liver_disease','diabetes_without_cc','diabetes_with_cc','paraplegia','renal_disease','malignant_cancer','severe_liver_disease','metastatic_solid_tumor','aids']
STATIC=['age','sex','admission_type','admission_location','first_careunit','bmi']
FLAGS=['mechanical_ventilation','vasopressor','renal_replacement','sedative']
VASO_IDS=[221906,221289,221749,222315,221662,221653]
SED_IDS=[222168,221668,225942,225150,221833] # audit dictionary and exclude noninfusion by rate
RRT_IDS=[225802,225803,225805,225809]
STATS=['mean','min','max','std','last']

def feature_names():
    variables=VITAL_NAMES+list(LABS)
    return [f'{v}__{s}' for v in variables for s in STATS]+[f'missing__{v}' for v in variables]+STATIC+CHARLSON+FLAGS

def _ident(s):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',s):raise ValueError('Invalid SQL identifier')
    return s

def _values(dictionary):
    return ',\n'.join(f"('{n}',{i},{lo},{hi})" for n,(ids,lo,hi) in dictionary.items() for i in ids)

def render_sql(hosp='mimiciv_hosp',icu='mimiciv_icu',derived='mimiciv_derived',strict_first_admission=False):
    """SQL creates temporary tables in one connection and returns the feature query."""
    h,i,d=map(_ident,[hosp,icu,derived]);strict='AND NOT EXISTS (SELECT 1 FROM '+h+'.admissions a0 WHERE a0.subject_id=b.subject_id AND a0.admittime<b.admittime)' if strict_first_admission else ''
    vs,ls=_values(VITALS),_values(LABS);ids=lambda x:','.join(map(str,x))
    vlist=VITAL_NAMES+list(LABS)
    piv=[];pivsel=[]
    for v in vlist:
        for stat in STATS:
            col=f'{v}__{stat}';piv.append(f"MAX({stat}_v) FILTER (WHERE variable='{v}') AS {col}");pivsel.append('p.'+col)
        col=f'missing__{v}';piv.append(f"(COUNT(*) FILTER (WHERE variable='{v}')=0)::int AS {col}");pivsel.append(f'COALESCE(p.{col},1) AS {col}')
    # The loader selects exact manuscript-style column order independently of SQL order.
    charlson=',\n'.join(f'COALESCE(MAX(ch.{c}),0)::int AS {c}' for c in CHARLSON)
    chsel=', '.join('history.'+c for c in CHARLSON)
    sql=f"""
CREATE TEMP TABLE qmed_base AS
SELECT b.*, a.admittime,a.dischtime,a.deathtime,a.hospital_expire_flag AS label,
 a.admission_type,a.admission_location, p.gender AS sex,
 p.anchor_age+EXTRACT(YEAR FROM a.admittime)::int-p.anchor_year AS age,
 b.intime+INTERVAL '24 hours' AS landmark
FROM (SELECT DISTINCT ON (subject_id) * FROM {i}.icustays ORDER BY subject_id,intime,stay_id) b
JOIN {h}.admissions a ON a.hadm_id=b.hadm_id AND a.subject_id=b.subject_id
JOIN {h}.patients p ON p.subject_id=b.subject_id;
CREATE TEMP TABLE qmed_eligible AS
SELECT * FROM qmed_base b WHERE age>=18 AND outtime>=landmark AND dischtime>landmark
 AND (deathtime IS NULL OR deathtime>landmark) AND label IN (0,1) {strict};
CREATE INDEX ON qmed_eligible(stay_id);
CREATE INDEX ON qmed_eligible(hadm_id);
CREATE TEMP TABLE qmed_events AS
WITH vm(variable,itemid,lo,hi) AS (VALUES {vs}),
lm(variable,itemid,lo,hi) AS (VALUES {ls}),
chart AS (
 SELECT e.stay_id,m.variable,c.charttime,
 CASE WHEN c.itemid=223761 THEN (c.valuenum-32)/1.8
 WHEN m.variable='fio2_percent' AND c.valuenum BETWEEN .20 AND 1.0 THEN c.valuenum*100
 ELSE c.valuenum END AS val,m.lo,m.hi
 FROM qmed_eligible e JOIN {i}.chartevents c ON e.stay_id=c.stay_id JOIN vm m USING(itemid)
 WHERE c.charttime BETWEEN e.intime AND e.landmark AND (c.storetime IS NULL OR c.storetime<=e.landmark)
 AND c.valuenum IS NOT NULL),
 validchart AS (SELECT stay_id,variable,charttime,val FROM chart WHERE val BETWEEN lo AND hi),
 gcs AS (SELECT stay_id,'gcs_total'::text AS variable,charttime,
 MAX(val) FILTER (WHERE variable='gcs_eye')+MAX(val) FILTER (WHERE variable='gcs_verbal')+MAX(val) FILTER (WHERE variable='gcs_motor') AS val
 FROM validchart WHERE variable IN ('gcs_eye','gcs_verbal','gcs_motor') GROUP BY stay_id,charttime),
 labs AS (SELECT e.stay_id,m.variable,l.charttime,l.valuenum AS val FROM qmed_eligible e
 JOIN {h}.labevents l ON l.hadm_id=e.hadm_id AND l.subject_id=e.subject_id JOIN lm m USING(itemid)
 WHERE l.charttime BETWEEN e.intime AND e.landmark AND (l.storetime IS NULL OR l.storetime<=e.landmark) AND l.valuenum BETWEEN m.lo AND m.hi),
 urine AS (SELECT e.stay_id,'urine_output'::text AS variable,o.charttime,
 SUM(CASE WHEN o.itemid=227488 THEN -o.value ELSE o.value END) AS val
 FROM qmed_eligible e JOIN {i}.outputevents o ON e.stay_id=o.stay_id
 WHERE o.itemid IN ({ids(URINE_IDS)}) AND o.charttime BETWEEN e.intime AND e.landmark
 AND (o.storetime IS NULL OR o.storetime<=e.landmark) AND o.value BETWEEN 0 AND 5000 GROUP BY e.stay_id,o.charttime)
SELECT stay_id,variable,charttime,val FROM validchart UNION ALL
SELECT stay_id,variable,charttime,val FROM gcs WHERE val IS NOT NULL UNION ALL
SELECT * FROM labs UNION ALL SELECT * FROM urine WHERE val>=0;
CREATE INDEX ON qmed_events(stay_id);
CREATE TEMP TABLE qmed_final AS
SELECT e.* FROM qmed_eligible e JOIN (SELECT stay_id FROM qmed_events GROUP BY stay_id
 HAVING COUNT(*) FILTER (WHERE variable='heart_rate')>0
 AND COUNT(DISTINCT variable) FILTER (WHERE variable IN ({','.join(repr(x) for x in LABS)}))>=2) v USING(stay_id);
CREATE INDEX ON qmed_final(stay_id);
CREATE TEMP TABLE qmed_pivot AS
WITH grouped AS (SELECT stay_id,variable,AVG(val) AS mean_v,MIN(val) AS min_v,MAX(val) AS max_v,
 COALESCE(STDDEV_POP(val),0) AS std_v,(ARRAY_AGG(val ORDER BY charttime DESC,val DESC))[1] AS last_v
 FROM qmed_events GROUP BY stay_id,variable)
SELECT stay_id,{','.join(piv)} FROM grouped GROUP BY stay_id;
"""
    query=f"""
SELECT e.subject_id,e.label,{','.join(pivsel)},e.age,e.sex,e.admission_type,e.admission_location,e.first_careunit,
 CASE WHEN wh.height_cm>0 THEN wh.weight_kg/POWER(wh.height_cm/100.0,2) END AS bmi,
 {chsel},
 (EXISTS (SELECT 1 FROM {i}.procedureevents p WHERE p.stay_id=e.stay_id AND p.itemid=225792
 AND p.starttime BETWEEN e.intime AND e.landmark AND (p.storetime IS NULL OR p.storetime<=e.landmark)))::int AS mechanical_ventilation,
 (EXISTS (SELECT 1 FROM {i}.inputevents p WHERE p.stay_id=e.stay_id AND p.itemid IN ({ids(VASO_IDS)}) AND p.rate>0
 AND p.starttime BETWEEN e.intime AND e.landmark AND (p.storetime IS NULL OR p.storetime<=e.landmark)))::int AS vasopressor,
 (EXISTS (SELECT 1 FROM {i}.procedureevents p WHERE p.stay_id=e.stay_id AND p.itemid IN ({ids(RRT_IDS)})
 AND p.starttime BETWEEN e.intime AND e.landmark AND (p.storetime IS NULL OR p.storetime<=e.landmark)))::int AS renal_replacement,
 (EXISTS (SELECT 1 FROM {i}.inputevents p WHERE p.stay_id=e.stay_id AND p.itemid IN ({ids(SED_IDS)}) AND p.rate>0
 AND p.starttime BETWEEN e.intime AND e.landmark AND (p.storetime IS NULL OR p.storetime<=e.landmark)))::int AS sedative
FROM qmed_final e JOIN qmed_pivot p USING(stay_id)
LEFT JOIN LATERAL (SELECT {charlson} FROM {h}.admissions prior JOIN {d}.charlson ch ON ch.hadm_id=prior.hadm_id
 WHERE prior.subject_id=e.subject_id AND prior.dischtime<=e.admittime AND prior.hadm_id<>e.hadm_id) history ON TRUE
LEFT JOIN LATERAL (SELECT
 (ARRAY_AGG(CASE WHEN c.itemid=226707 THEN c.valuenum*2.54 WHEN c.itemid=226730 THEN c.valuenum END ORDER BY c.charttime) FILTER (WHERE c.itemid IN (226707,226730) AND c.valuenum>0))[1] AS height_cm,
 (ARRAY_AGG(c.valuenum ORDER BY c.charttime) FILTER (WHERE c.itemid IN (226512,224639) AND c.valuenum BETWEEN 20 AND 400))[1] AS weight_kg
 FROM {i}.chartevents c WHERE c.stay_id=e.stay_id AND c.itemid IN (226707,226730,226512,224639)
 AND c.charttime BETWEEN e.intime AND e.landmark AND (c.storetime IS NULL OR c.storetime<=e.landmark)) wh ON TRUE
ORDER BY e.subject_id
"""
    return sql,query

def prepare(out,dsn=None,hosp='mimiciv_hosp',icu='mimiciv_icu',derived='mimiciv_derived',strict_first_admission=False,sql_only=False):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);setup,query=render_sql(hosp,icu,derived,strict_first_admission)
    if sql_only:out.write_text(setup+'\n'+query+';\n');return str(out)
    try:import psycopg
    except ImportError as e:raise RuntimeError('Install psycopg[binary] and load authorized MIMIC tables, or use --sql-only') from e
    if not (dsn or os.getenv('MIMIC_DSN')):raise ValueError('Set MIMIC_DSN environment variable (do not commit credentials)')
    tmp=out.with_suffix(out.suffix+'.tmp')
    try:
        with psycopg.connect(dsn or os.environ['MIMIC_DSN']) as conn:
            with conn.cursor() as cur:
                cur.execute(setup)
                audit={}
                for table in ['qmed_base','qmed_eligible','qmed_final']:
                    cur.execute(f'SELECT COUNT(*),COALESCE(SUM(label),0) FROM {table}');n,positive=cur.fetchone();audit[table]={'patients':n,'positive':positive}
                with cur.copy('COPY ('+query+') TO STDOUT WITH CSV HEADER') as copy, tmp.open('wb') as f:
                    for chunk in copy:f.write(chunk)
        tmp.replace(out);out.with_suffix('.cohort.json').write_text(json.dumps(audit,indent=2));return str(out)
    finally:
        if tmp.exists():tmp.unlink()
