# Data

## `dataset_uci.csv`

The **Gallstone** dataset from the UCI Machine Learning Repository (dataset ID 1150):
<https://archive.ics.uci.edu/dataset/1150/gallstone-1>

* 319 rows (one per person) and 39 columns: the target `Gallstone Status` plus 38 demographic,
  bioimpedance and laboratory features. There are no missing values.
* Collected at the Internal Medicine Outpatient Clinic of Ankara VM Medical Park Hospital
  (June 2022 to June 2023). 161 of the 319 people were diagnosed with gallstone disease.
* This copy is the file used in the original MSDA 665 Project 1 notebook, unchanged.

### Target coding

In this file, `Gallstone Status` = **1 means gallstones** (158 rows) and **0 means no gallstones**
(161 rows). This follows the original project, which labels class 1 as "Gallstone status - Yes",
and the dataset's introductory paper (Esen et al., 2024), which states that 1 represents a person
with gallstones. The UCI web page's variable notes describe the coding the other way round
(0 = Yes, 1 = No).

### Citation

Esen, I., Arslan, H., Aktürk, S., Gülşen, M., Kültekin, N., & Özdemir, O. (2024).
*Gallstone* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.1097/md.0000000000037258

Introductory paper: Esen, İ., Arslan, H., Aktürk Esen, S., Gülşen, M., Kültekin, N., & Özdemir, O.
(2024). Early prediction of gallstone disease with a machine learning-based method from
bioimpedance and laboratory data. *Medicine, 103*(8), e37258.
https://doi.org/10.1097/MD.0000000000037258

### License

The dataset is licensed under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
license, which allows redistribution with attribution. It is included here unmodified.
The MIT license in the repository root covers the code, not the dataset.
