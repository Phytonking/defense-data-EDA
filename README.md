# Defense Spending and State Economies (CSE 163 Final Project)
Avi Agola. This is a project that focused on tracking the overall economic impacts of increased national defense spending within the United States.
In specific, I worked to track on which states benefit from the defense spending of the US. 

## Requirements
- Python 3.12 or newer (reports.py uses multi-line f-strings that need 3.12)
- Install: pip install -r requirements.txt
- Internet access: the data is pulled live from the USAspending,
  Census ACS and BLS APIs. No downloads or API keys needed.

## Files
- data.py: Pulls all of the data from the various API sources in organizes them into csv files in the data/ folder (if not present, it will create it)
- reports.py: Main file to run to have all of the data be pulled as per data.py and then build out table reports and put them into figures/ folder (if not present, it will create it)
- tests.py: Tests calculation functions from both data.py and reports.py

## How to reproduce
1. git clone https://github.com/Phytonking/defense-data-EDA/ and cd into it
2. pip install -r requirements.txt
3. python reports.py  (takes about 39 seconds, will print out all details and calculations in depth and leave the figures and data in their respective folders)
4. Figures are saved to figures/; tables to data/
5. python tests.py  (no output means all tests passed)

## Notes
- USAspending can revise past totals, so reruns may differ slightly.
- BLS limits unregistered users to about 25 requests a day; one run uses 2.
