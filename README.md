# Improvement of "Artificial intelligence adoption and the demand for managerial expertise" (Alekseeva, Azar, Giné and Samila)

Working paper "AI Adoption and the Demand for Managerial Expertise", KU Leuven MSI Discussion Paper 2412, September 2024. Published in the Strategic Management Journal, 2026 (doi 10.1002/smj.70099). This improvement rests on the working paper.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper by the census project, for every step behind the main result (Table 3, column 2: the effect of a firm's AI share of job postings on its number of managerial postings, with a Bartik-style instrument). The code was tested only on made-up files. It has never run on the authors' data. Everything is in `improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: KU Leuven MSI Discussion Paper 2412 (September 2024). The published article: https://doi.org/10.1002/smj.70099. The authors published no code and no data for it. Section 2 of the report lists the places searched.
- **Lightcast (formerly Burning Glass) US job postings, 2010 to 2022**, with skills and the software and specialized flags of the skill taxonomy: licensed from Lightcast.
- **Compustat North America annual**: licensed, usually through WRDS.
- **A link from Lightcast employer names to Compustat gvkey**: the authors' link is not published; the user builds one.
- **County Business Patterns 2010, county file** (public): https://www.census.gov/programs-surveys/cbp/data/datasets.html.
- **County to commuting zone crosswalk, 1990 zones** (public): David Dorn's data page, https://www.ddorn.net/data.htm (file `cw_cty_czone`).

## Running

Python 3 with numpy and pandas. From `improved/`, with the seven input files in one folder (names and columns in `log/frozen.txt`):

    python3 code/run_all.py <inputs folder>          # Table 3, columns (1) and (2), into out/

To test on made-up files (about 230 MB written, a few minutes):

    python3 test/make_fake.py <folder> 7
    python3 test/test_all.py <folder>
    python3 test/planted.py <folder>
