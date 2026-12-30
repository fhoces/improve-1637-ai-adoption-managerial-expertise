# Improvement report: AI adoption and the demand for managers

| | |
|---|---|
| Study | Artificial intelligence adoption and the demand for managerial expertise |
| Authors | Liudmila Alekseeva, José Azar, Mireia Giné and Sampsa Samila, 2024 (working paper); Strategic Management Journal, 2026 |
| Version used | Working paper "AI Adoption and the Demand for Managerial Expertise", KU Leuven MSI Discussion Paper 2412, September 2024 |
| Census score before | 2 of 6: method described in detail; no code or data published |
| Census score after | 3 of 6: code written from the paper, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 28 December 2026 |
| Done by | Claude Opus, under the census project's improvement protocol |
| Cost | 5.65 dollars at API list prices: 2.57 for the searches, the code and its checks and 3.08 for the second check and this repository |

## 1. Summary
The authors published no code, and their data (Lightcast job postings and Compustat firm records) are sold under licence. This repository adds code, written from the paper, that goes from the job postings and the firm records to the main result: Table 3, column (2), where one percentage point more AI postings raises a firm's managerial postings by about 7.5 percent (coefficient 0.072, standard error 0.021). The code was tested only on made-up files, so the paper's number was not computed again.

## 2. What the authors published
The paper describes the method in detail. No code, data or replication package was found. Places searched on 23 December 2026 (at the census score) and again on 28 December 2026: GitHub (no result), DataCite (no record), Zenodo and Hugging Face (no result), the Crossref record of the article (no linked dataset or supplement). The publisher's page of the article refused automated access, so its data availability statement and supporting information were not read. An open copy of the published article is listed on the KU Leuven repository (Lirias); it was not opened in this improvement.

## 3. What was improved
`code/` holds the steps of the paper in Python. The AI step marks seed postings whose skills or job title name machine learning, natural language processing, computer vision or artificial intelligence (or an abbreviation), gives each skill the share of its postings that are seeds, leaves out skills seen in fewer than 20 postings, and marks a posting as AI-related when the mean of its skills is above 10 percent (section 2.1). The firm step counts, by firm and year, all postings, AI postings, managerial postings (SOC 11) and postings with specialised software skills. The instrument step builds the Bartik exposure of equation 3: 2010 employment shares of 3-digit industries in each commuting zone, times the national AI share of each industry and year, averaged over the zones where the firm posted in 2010. The sample step applies the drops of section 2.2 in a stated order, and the estimation step runs two-stage least squares with firm and year effects and errors clustered by firm. `code/settings.json` holds every choice the paper leaves open, with its place in the paper.

`test/` holds a generator of made-up files in the layout of the real inputs, the checks, and six planted errors.

## 4. How it was checked
All checks ran on made-up files, by the agent that wrote the code.
- The AI step on a hand example of eight postings: relatedness values and flags as computed by hand. Passed.
- The exposure on a hand example of two counties, one suppressed cell and one firm: 0.02 as computed by hand. Passed.
- The firm-year panel rebuilt from about 1.7 million made-up postings equals, cell by cell, the panel the generator wrote by itself (8,950 firm-years; 6,783 in the regression sample). Passed.
- The estimator on a made-up panel of 5,000 firms with a known effect of 0.07: two-stage least squares gives 0.0687, ordinary least squares is biased away. Passed.
- Slopes after removing the fixed effects equal those of a regression with all the dummies. Passed.
- On the made-up postings, the estimate is 0.0914 (0.0178) against a true 0.07, within two standard errors. Passed, a weak check at this size.
- Six planted errors, each caught: managers taken on the first SOC digit, the exclusion of NAICS 51 and 54 skipped, equal weights across zones, firm records merged one year off, the 20-posting cut-off ignored, the AI share divided by managerial postings.
- A clean copy of the code rebuilt the made-up files and gave the same results.
- A second agent, who had not built it, wrote its own version of the main steps from the paper before reading this code. On the same made-up files it gave 0.0908 against 0.0914. The gap came from one choice that was not listed: whether postings without an employer name count in the industry AI shares of the instrument. It is now a switch; set to false, the code gives 0.0908. The second agent planted two more errors (firm weights from all years instead of 2010, and 4-digit County Business Patterns rows added to the 3-digit sums): both were caught by the exact rebuild of the firm-year panel. Over 14 draws of the made-up files the estimate centres on 0.074 against the true 0.07, so 0.0914 is a chance result of one draw.

## 5. What it does not do
It does not give the paper's number: it has never run on the authors' data. It cannot rebuild the authors' link between Lightcast employer names and Compustat firms (a name match with manual checks and a web search algorithm); a user must supply that link. It does not rebuild the other tables (subperiods, skills, salaries) or the keyword measure of Table A1.

## 6. Choices the paper does not state
Twenty-five choices are listed in `out/choices.tsv`. Those that may matter most: which abbreviations count in the AI step (AI, ML and NLP; "CV" is left out because it mostly means a curriculum vitae); whether skill relatedness is computed over all postings or only those of matched firms (all); whether the 30-manager minimum is a total or a yearly count (total); how suppressed County Business Patterns cells are filled (midpoint of the size class); which commuting zones are used (1990); how a firm-year with no managerial posting is treated (left out, since the outcome is a logarithm); and whether postings without an employer name count in the industry AI shares of the instrument (they do).

## 7. How to get the data
- Lightcast (formerly Burning Glass) US job postings, 2010 to 2022, with skills and the software and specialized flags of its skill taxonomy: licensed from Lightcast.
- Compustat North America annual: licensed, usually through WRDS.
- A link from Lightcast employer names to Compustat gvkey: not published by the authors; the user builds one.
- County Business Patterns 2010, county file: free from the U.S. Census Bureau.
- County to commuting zone crosswalk (1990): free from David Dorn's data page.
None of these was obtained in this improvement. The repository holds no data.

## 8. How to run it
Python 3.11 with numpy 1.26 and pandas 2.2. From the folder `improved/`: put the seven input files (names and columns in the frozen note) in one folder, then run `python3 code/run_all.py <inputs folder>`. To test: `python3 test/make_fake.py <folder>`, then `python3 test/test_all.py <folder>` and `python3 test/planted.py <folder>`.

## 9. Files
`improved/`: `code/` (the steps and the settings), `test/` (generator, checks, planted errors), `out/` (results on made-up files, the checks, the list of choices), `log/` (the note written before any run, and the search).
