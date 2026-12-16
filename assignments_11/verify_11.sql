-- Query 1: Verify raw weather records

SELECT
    COUNT(*) AS total_raw_records,
    MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;

-- Query 1 Results:
-- total_raw_records: 365
-- latest_loaded_at: 2026-12-16 04:54:55.770744+00

-- Query 2: Verify enriched weather records


SELECT
    COUNT(*) AS total_enriched_records,
    MAX(enriched_at) AS latest_enriched_at,
    ROUND(
        100.0 * (
            SELECT COUNT(*)
            FROM weather_enriched
            WHERE good_for_running = TRUE
        ) / NULLIF(COUNT(*), 0),
        1
    ) AS percent_good_for_running
FROM weather_enriched;

-- Query 2 Results:
-- total_enriched_records: 365
-- latest_enriched_at: 2026-12-16 06:13:36.220857+00
-- percent_good_for_running: 27.9


-- Verification observations

-- 1. Do the timestamps reflect the most recent
--    pipeline execution? Why or why not?

-- No, The database shows the latest loaded_at timestamp 
-- as December 16, 2026, at 04:54 UTC and the latest 
-- enriched_at timestamp as December 16, 2026, at 06:13 UTC. 
-- However, these timestamps track when records were last 
-- loaded or enriched, not necessarily when the entire pipeline 
-- was last executed. Since the upsert operation does not 
-- necessarily update the timestamps of existing records, and 
-- the transform task skips records that have already been 
-- enriched, rerunning the pipeline may not generate new 
-- timestamps. The Prefect dashboard is a more reliable place 
-- to verify the actual execution time.


-- 2. Is the percentage of days classified as
--    good for running reasonable for Houston?

-- Yes, the 27.9% appears reasonable given Houston's weather 
-- conditions throughout the year. Hot and humid summers, 
-- frequent rainfall, and occasional unfavorable temperatures 
-- can reduce the number of days suitable for outdoor running. 
-- However, this percentage is based on the ML classifier's 
-- predictions and its established criteria, so additional 
-- testing against actual labeled weather data would be needed 
-- to determine how accurately it represents Houston's running 
-- conditions.