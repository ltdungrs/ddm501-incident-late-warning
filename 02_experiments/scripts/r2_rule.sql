-- R2: share of late tickets in FIT per (assignment_group, subcategory); a pair with fewer than 20 tickets
-- falls back to the group, a group with fewer than 20 falls back to the overall share.
-- A missing group or subcategory ('?') is a value of its own.
WITH pair AS (
    SELECT assignment_group, subcategory, AVG(late) AS rate, COUNT(*) AS n
    FROM fit GROUP BY assignment_group, subcategory
), grp AS (
    SELECT assignment_group, AVG(late) AS rate, COUNT(*) AS n
    FROM fit GROUP BY assignment_group
), overall AS (
    SELECT AVG(late) AS rate FROM fit
)
SELECT s.i,
       CASE WHEN p.n >= 20 THEN p.rate WHEN g.n >= 20 THEN g.rate ELSE o.rate END AS score
FROM score AS s
LEFT JOIN pair AS p ON p.assignment_group = s.assignment_group AND p.subcategory = s.subcategory
LEFT JOIN grp AS g ON g.assignment_group = s.assignment_group
CROSS JOIN overall AS o
ORDER BY s.i;
