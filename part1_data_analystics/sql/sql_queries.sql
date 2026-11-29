-- 1.1 Data set is loaded into SQLite
select count(*) from Metro_Interstate_Traffic_Volume

-- 1.1 Sample records from the dataset
select * from Metro_Interstate_Traffic_Volume

--1.2 Analyse annual traffic trends
SELECT
    strftime('%Y', date_time) AS year,
    SUM(traffic_volume) AS total_traffic_volume,
    SUM(traffic_volume) -
    LAG(SUM(traffic_volume)) OVER (ORDER BY strftime('%Y', date_time)) AS change_from_previous_year
FROM Metro_Interstate_Traffic_Volume
WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
GROUP BY strftime('%Y', date_time)
ORDER BY year;


-- 1.3 Analyse temperature around holidays
-- Compare temperature patterns for 2015, 2016 and 2017 during:
SELECT
	strftime('%Y-%m', date_time) AS year,
    avg(temp) as average_temp,
	SUM(traffic_volume) AS total_traffic_volume,
    SUM(traffic_volume) -
    LAG(SUM(traffic_volume)) OVER (ORDER BY strftime('%Y-%m', date_time)) AS change_from_previous_year
FROM Metro_Interstate_Traffic_Volume
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
and holiday in ('New Years Day','Labor Day')
GROUP BY strftime('%Y-%m', date_time)
ORDER BY year;

-- During New year day
SELECT
	strftime('%Y-%m', date_time) AS year,
    avg(temp) as average_temp,
	SUM(traffic_volume) AS total_traffic_volume,
    SUM(traffic_volume) -
    LAG(SUM(traffic_volume)) OVER (ORDER BY strftime('%Y-%m', date_time)) AS change_from_previous_year
FROM Metro_Interstate_Traffic_Volume
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
and holiday in ('New Years Day')
GROUP BY strftime('%Y-%m', date_time)
ORDER BY year;

-- During labour day.
SELECT
	strftime('%Y-%m', date_time) AS year,
    avg(temp) as average_temp,
	SUM(traffic_volume) AS total_traffic_volume,
    SUM(traffic_volume) -
    LAG(SUM(traffic_volume)) OVER (ORDER BY strftime('%Y-%m', date_time)) AS change_from_previous_year
FROM Metro_Interstate_Traffic_Volume
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
and holiday in ('Labor Day')
GROUP BY strftime('%Y-%m', date_time)
ORDER BY year;

-- 2.1 Traffic volume statistic
SELECT AVG(traffic_volume) AS mean_traffic,
--	MIN(traffic_volume) AS min_traffic,
--    MAX(traffic_volume) AS max_traffic,
    MAX(traffic_volume) - MIN(traffic_volume) AS range_traffic,
	SUM((traffic_volume - (SELECT AVG(traffic_volume) FROM Metro_Interstate_Traffic_Volume)) * 
	(traffic_volume - (SELECT AVG(traffic_volume) FROM Metro_Interstate_Traffic_Volume)))/(COUNT(traffic_volume))
	AS variance,
	SQRT(AVG(traffic_volume * traffic_volume) - AVG(traffic_volume) * AVG(traffic_volume)) AS stddev
	FROM Metro_Interstate_Traffic_Volume;

-- 2.1 Traffic volume statistic (median calculation.)
SELECT AVG(traffic_volume) AS median_traffic
FROM(SELECT traffic_volume FROM Metro_Interstate_Traffic_Volume
    ORDER BY traffic_volume 
    LIMIT 2 - ( SELECT COUNT(*) % 2  from Metro_Interstate_Traffic_Volume)
    OFFSET(SELECT (COUNT(*) - 1) / 2 from Metro_Interstate_Traffic_Volume));

	
--- 2.2 Calculate Correlation Coefficient

SELECT
( AVG(temp * traffic_volume) - AVG(temp) * AVG(traffic_volume))
/( SQRT(AVG(temp * temp) - AVG(temp) * AVG(temp)) * SQRT(AVG(traffic_volume * traffic_volume) - AVG(traffic_volume) * AVG(traffic_volume))
) AS correlation_coefficient 
FROM Metro_Interstate_Traffic_Volume;

--- 3.1 Basic probability 
SELECT
    COUNT(*) AS total_records,
    SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS P_Congestion,
    SUM(CASE WHEN weather_main = 'Clear' THEN 1 ELSE 0 END) * 1.0/COUNT(*) AS P_Clear_Weather,
    SUM(CASE WHEN traffic_volume > 5500 AND weather_main = 'Clear' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS P_Congestion_And_Clear
FROM Metro_Interstate_Traffic_Volume;


-- 3.2 Conditional Probability - P(Clear Weather | Congestion)

SELECT COUNT(CASE WHEN traffic_volume > 5500 AND weather_main = 'Clear' THEN 1 END) * 1.0  /
       COUNT(CASE WHEN traffic_volume > 5500 THEN 1 END) AS P_Clear_Given_Congestion
FROM Metro_Interstate_Traffic_Volume;


-- 3.2 Conditional probability : P(High Temperature | Congestion), where high temperature > 292K 
SELECT COUNT(CASE WHEN traffic_volume > 5500 AND temp > 292 THEN 1 END) * 1.0 /
       COUNT(CASE WHEN traffic_volume > 5500 THEN 1 END) AS P_HighTemp_Given_Congestion
FROM Metro_Interstate_Traffic_Volume;

-- 3.2 Conditional probability : For Congestion and Clear Weather 

SELECT COUNT(CASE WHEN traffic_volume > 5500 THEN 1 END) * 1.0 / COUNT(*) AS Congestion,
       COUNT(CASE WHEN weather_main='Clear' THEN 1 END) * 1.0 / COUNT(*) AS ClearWeather,
       COUNT(CASE WHEN traffic_volume > 5500 AND weather_main='Clear'
       THEN 1 END) * 1.0 / COUNT(*) AS Congestion_ClearWeather FROM Metro_Interstate_Traffic_Volume;
	   

-- 3.2 Conditional probability : odds ratio of congestion in clear versus cloudy weather. 

WITH weather_counts 
    AS (
    SELECT SUM(CASE WHEN weather_main='Clear' AND traffic_volume > 5500 THEN 1 ELSE 0 END) AS clear_cong,
           SUM(CASE WHEN weather_main='Clear' AND traffic_volume <= 5500 THEN 1 ELSE 0 END) AS clear_not_cong,
           SUM(CASE WHEN weather_main='Clouds' AND traffic_volume > 5500 THEN 1 ELSE 0 END) AS cloudy_cong,
           SUM(CASE WHEN weather_main='Clouds' AND traffic_volume <= 5500 THEN 1 ELSE 0 END) AS cloudy_not_cong
    FROM Metro_Interstate_Traffic_Volume )
SELECT (clear_cong * 1.0 / clear_not_cong) / (cloudy_cong * 1.0 / cloudy_not_cong) AS odds_ratio
FROM weather_counts;
