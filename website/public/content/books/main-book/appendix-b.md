## Appendix B - Data Dictionary and Sample Rows

The generated dataset: 1,200 rows, 11 columns, 19.1% attrition, seeded at 42. Summary statistics (computed from the actual file): age spans 22-57 (mean 39.0); tenure 3-250 months (mean 83.1); monthly income $2,200-$13,735 (mean $5,614); overtime 0.1-28 hours (6.4% missing, mean 6.1); commute 0.5-34 km (mean 12.3); engagement 38.3-98.0 (4.6% missing, mean 71.6).

**First six rows of employees.csv (sample data)**
| id | age | department | job_level | income | tenure | overtime | commute | engagement | rating | attrition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EMP-10001 | 38 | Engineering | Senior | 6181 | 113 | 5.3 | 13.7 | 69.4 | Solid | 0 |
| EMP-10002 | 43 | Finance | Associate | 4967 | 115 | 3.4 | 19.4 | 68.5 | Solid | 0 |
| EMP-10003 | 27 | Operations | Lead | 8739 | 75 | 0.8 | 12.8 | 54.9 | Developing | 0 |
| EMP-10004 | 44 | Finance | Senior | 8209 | 84 | 0.4 | 12.9 | 79.1 | Solid | 0 |
| EMP-10005 | 55 | Customer Support | Junior | 3640 | 18 | 9.2 | 12.3 | 79.5 | Solid | 0 |
| EMP-10006 | 26 | Operations | Principal | 11340 | 3 | 1.8 | 2.6 | 83.6 | Outstanding | 0 |

**Column contract**
| Column | Role | Type | Missing | Notes |
| --- | --- | --- | --- | --- |
| employee_id | identifier | string | 0% | EMP-10001 ... EMP-12200; never a feature |
| age | feature | integer | 0% | 22-58 |
| department | feature | category | 0% | 6 allowed values (settings.py) |
| job_level | feature | category | 0% | Junior / Associate / Senior / Lead / Principal |
| monthly_income | feature (regression target in Ch. 5) | integer | 0% | dollars |
| tenure_months | feature | integer | 0% | 3-380 |
| overtime_hours | feature | float | 6.4% | monthly hours, gamma-shaped |
| commute_km | feature | float | 0% | one-way kilometres |
| engagement_score | feature | float | 4.6% | survey 0-100 |
| performance_rating | feature | category | 0% | Developing / Solid / Outstanding |
| attrition | target | 0/1 | 0% | 19.1% positive |
