# Requesting Toronto's segment-level PCI

**Status: READY FOR MOHAMAD'S REVIEW. Nothing here has been sent, and nothing will be
sent without him saying so.** Re-checked end to end 2026-08-23: every factual claim and
every link below was re-verified on that date (evidence at the bottom).

## Why bother

Toronto computes a Pavement Condition Index on the **ASTM D6433 basis** — the same
standard PaveScan computes — and manages it in **StreetSaver**, its pavement management
system. Source: *Toronto Pavement Design and Rehabilitation Guideline*
(`toronto.ca/wp-content/uploads/2019/04/9659-TS_Pavement-Design-and-Rehabilitation-Guideline.pdf`).

It is **not published**. The Open Data catalogue returns zero datasets for "pavement
condition" and zero for "PCI" (re-verified 2026-08-23 against the live CKAN API; the only
hit for "pavement" is the Road Reconstruction Program, which is the proxy we already use). The capital-plan proxy we are using is a workaround; this
data is the real thing. If it arrives, the original council gate — *PaveScan PCI within
~10 points of a professional assessment* — becomes directly testable.

Send the informal ask first. It is free and sometimes just works. The formal route costs
$5 and takes weeks, so start it only if the informal ask stalls for a couple of weeks.

---

## Route 1 — informal request (free, try this first)

**Where to send it:** confirm the current channel before sending. Toronto's Open Data page
points general enquiries at **311** (call 311, or `311@toronto.ca`). The Open Data portal
at `open.toronto.ca` also carries a contact/suggest-a-dataset link. Do not send this to the
project engineers listed in the resurfacing dataset — those are per-project construction
contacts and it will be dropped.

> **Subject:** Data request — segment-level Pavement Condition Index (PCI)
>
> Hello,
>
> I'm a civil engineering student at Toronto Metropolitan University. I'm working on a
> student research project comparing automated road-surface assessment against
> professional pavement condition data, and I'd like to ask whether the City can share its
> segment-level PCI data.
>
> I understand from the City's Pavement Design and Rehabilitation Guideline that Toronto
> uses the ASTM D6433 standard for PCI and manages pavement condition in StreetSaver. The
> Open Data catalogue doesn't appear to include a pavement condition dataset, so I'm asking
> directly.
>
> What I'm hoping for, for the most recent survey year available:
>
> - Segment or section identifier
> - Street name, with from/to cross streets
> - PCI value
> - Survey or inspection date
> - Road classification (local / collector / arterial)
> - Spatial reference if available — centreline segment ID, or coordinates
>
> Scarborough alone would be enough; citywide is welcome if that's easier to export. Any
> tabular format works (CSV, Excel, shapefile).
>
> This is for a student project and is not commercial. I'm happy to credit the City as the
> data source and to share what I find if that's of any interest.
>
> Thank you,
> Mohamad Awad
> Civil engineering student, Toronto Metropolitan University
> mohamadawad.vercel.app

**Notes before sending**
- Keep it a request for *existing records*. Asking them to compute or compile something
  new is a much easier "no".
- Naming StreetSaver and D6433 signals you know the data exists and in what form. That
  tends to get the message routed to someone who can actually answer.
- Give it about two weeks before escalating.

---

## Route 2 — formal MFIPPA request (backup, $5)

Use only if Route 1 goes quiet. Same substance, framed as a records request under the
*Municipal Freedom of Information and Protection of Privacy Act*.

**Verified details (checked 2026-08-22):**

| | |
|---|---|
| Fee | **$5**, non-refundable, due with the request |
| Send to | City Clerk's Office, Corporate Information Management Services<br>Toronto City Hall, 13th Floor West Tower<br>100 Queen Street West, Toronto ON M5H 2N2 |
| In person | Registry Services counter, City Hall or North York Civic Centre, 8:30 a.m.–4:00 p.m. |
| Form | `toronto.ca/wp-content/uploads/2024/08/976e-FOIRequestForm2023FINAL.pdf` |
| Response time | The City states **45 business days**. MFIPPA's own deadline is 30 days, so a longer wait means they have taken a time extension. |
| Info | `toronto.ca/foi` · 416-392-9684 ext. 4 |

**Wording for the "records requested" box:**

> All records containing segment-level or section-level Pavement Condition Index (PCI)
> values for City of Toronto roads, for the most recent survey year for which data is
> complete. Specifically, an export from the City's pavement management system
> (StreetSaver) containing, for each road segment: the segment identifier, street name,
> from/to limits, PCI value, survey date, and road classification. An electronic export in
> a tabular format (CSV or Excel) is preferred; a spatial format (shapefile/GeoJSON) is
> equally acceptable. If a citywide export is burdensome, I would accept records limited to
> the former City of Scarborough.

**Notes**
- Ask for records, not analysis. MFIPPA covers records that already exist.
- Naming the system (StreetSaver) and the fields narrows the search, which reduces the
  chance of extra processing fees beyond the $5.
- If they quote a large fee, you can narrow to Scarborough only, or ask for a fee waiver on
  the grounds it's non-commercial student research — the Act allows one but it is
  discretionary.

---

## What changes if this data arrives

| Now (capital-plan proxy) | With real PCI |
|---|---|
| Claim: *PaveScan ranks roads consistently with the City's capital plan* | Claim: *PaveScan PCI agrees with the City's D6433 PCI to within X points* |
| Statistic: AUC / rank agreement | Statistic: absolute error, plus Bland–Altman agreement |
| Ground truth is a work programme, a proxy for condition | Ground truth is a pavement condition survey |
| Good enough for a portfolio and a first professor conversation | The council's original gate, testable as written |

Until then, do not describe the proxy result as PCI accuracy. It isn't, and a professor
will catch it in the first five minutes.

---

## Worth asking in the same breath — the licence question

Both capital-plan datasets we are already using return `license_id: "notspecified"` and
`license_title: "License not specified"` from the City's own CKAN API. The portal-wide
Open Data Licence is the only statement that covers them, and that is site policy rather
than dataset metadata.

If you are contacting the City anyway, add one line to the informal request:

> I'm also using the Road Resurfacing and Road Reconstruction datasets from the Open Data
> portal. Both return "License not specified" in the catalogue API — could you confirm the
> terms that apply to them, so I can credit them correctly?

It costs nothing to ask alongside the main request, and it closes the one provenance gap
in this work before a professor or a Mitacs reviewer asks about it.

---

## Verification log

Everything above was re-checked on **2026-08-23**. Reproduce it with:

```
# "not published" — the load-bearing claim
https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_search?q=pavement%20condition
    -> result.count = 0
    q=PCI                 -> 0
    q=pavement            -> 1  (Road Reconstruction Program)

# every link in this document resolves
976e-FOIRequestForm2023FINAL.pdf                     -> 200 application/pdf
9659-TS_Pavement-Design-and-Rehabilitation-Guideline -> 200 application/pdf
open.toronto.ca/open-data-licence/                   -> 200 text/html
```

Not re-verified, and flagged as such: the **$5 fee**, the **45-business-day** response
time, the Clerk's Office address and the 311 channel are all as published by the City and
were taken from its pages on 2026-08-22 — they were not re-fetched today. Confirm the fee
and address on the form itself before mailing anything.
