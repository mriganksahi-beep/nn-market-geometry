# Reference data built for this project

`business_groups.csv` (lesson 5b): listed companies in the same Indian promoter group, keyed by the NSE symbol used in
the data layer (current symbol after renames). `from` is the date the company came under the group's control, where
that happened after 2010 (blank: throughout the sample). Built by hand from public information on group holdings
(company annual reports and stock-exchange shareholding filings; widely reported acquisitions: L&T–Mindtree July 2019,
Reliance–Network18 July 2014, Tata Steel–Bhushan Steel May 2018, Adani–ACC/Ambuja September 2022, Adani–NDTV December
2022). Only groups with two or more listed members are included. Contested or split families (the Jindal companies, TVS
and Sundaram) are left out rather than guessed. After independent review, companies in the data layer's membership history that have since delisted, merged or
failed were added (e.g. Aditya Birla Nuvo, Reliance ADAG's Reliance Naval and Reliance Home Finance, Sterlite, JSW Ispat,
Mahindra Logistics, Nelco), and LTIMindtree (symbol LTM). Approximate control dates: Reliance Naval (Pipavav Defence),
Reliance ADAG from January 2016; JSW Ispat, JSW from December 2010; Cairn India, Vedanta from 8 December 2011. Groups that
ended (e.g. ACC and Ambuja under Holcim before September 2022) are not represented. Known limitation: a hand-built list
can still lean towards survivors, so lesson 5b's R1b must also hold among stock-days outside any listed group.
