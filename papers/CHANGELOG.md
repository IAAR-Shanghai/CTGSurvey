# Literature Catalog Corrections

## December 27, 2026 — Citation check

The English and Chinese editions now cite [Translate-and-Revise](https://aclanthology.org/2024.ccl-1.82/) in Section 6.1.1 and Table 4. Table 7 distinguishes the source of Amazon reviews from the five-class benchmark and names the specific repetition metric used in the cited study.

The [reference audit](searches/reference_audit.csv) follows the revised bibliography order. We checked bylines against the paper PDFs, corrected publication and affiliation details in the catalog, and recorded which preprint revisions the bibliography cites. Existing citation keys are unchanged.

## Homepage paper lists

Both homepages now show the reading list in full. Each entry links to its paper. The category pages retain additional affiliations. The generator compares the catalog against the [original reading list](searches/2026-11-04/baseline.csv), screening records, and [manuscript references](searches/reference_audit.csv).

The comparison recovered 47 cited works outside the previous reading list. These include URIAL, LIMA, RealToxicityPrompts, BLEU, and ROUGE. We added separate pages for metrics, datasets, and background studies. The six method categories and the November 4, 2026 literature cutoff remain unchanged.

We matched earlier titles and preprints to their cited editions using the reference audit and retained earlier links in the catalog notes. The entry for P-Tuning v2 now uses the [ACL title and BibTeX](https://aclanthology.org/2022.acl-short.8/). The [paper PDF](https://aclanthology.org/2022.acl-short.8.pdf) gives the full author names.

## Constrained translation

[PR #4](https://github.com/IAAR-Shanghai/CTGSurvey/pull/4) by [@passionate11](https://github.com/passionate11) contributed [Translate-and-Revise](https://aclanthology.org/2024.ccl-1.82/) to Prompt Engineering. The author order and affiliations follow the [paper](https://aclanthology.org/2024.ccl-1.82.pdf). The ACL Anthology BibTeX export uses the catalog key `huang_ccl24_TAR` and omits the abstract.

## Bilingual survey and reading catalog

Aligned the catalog with the survey tables for PPLM, CHRT, latent code search, DCG, DisCup, TARA, LM-Steer, FAST, and DiffLM. The notes retain secondary mechanisms for hybrid methods. The [search record](searches/README.md) links the bibliography, source checks, and dated screening files.

## Related surveys on 2026-11-06

Added the text style transfer survey by Jin et al. (2022) and retained the entry for the controllable summarization survey by Urlana et al. (2024). The literature cutoff remains November 4, 2026.

## Benchmark coverage follow-up on 2026-11-04

Added COLLIE (ICLR 2024), InFoBench (ACL Findings 2024), CFBench (ACL 2025), and Multi-IF (arXiv 2024), bringing the reading catalog to 257 records. All four use official BibTeX exports and the established manuscript key convention. Updated the evaluation reading page and supplemental bibliography; complete author lists and publication-time institutions are retained. Source exports are archived separately in [the follow-up manifest](sources/bibtex-2026-11-04-followup/manifest.csv).


## BibTeX synchronization on 2026-11-04

Imported the literature update into the [eight bibliography files](../latex/bib/): 107 additions and eight refreshed entries, preserving every existing manuscript citation key. The 115 source records comprise 111 official exports, one DBLP export and three Crossref exports.

New keys follow `surname_venueYY_Method`; the reading catalog and supplemental bibliography use the same keys. Replaced the earlier provisional supplemental records with exported citations. Preserved the source entry types, complete author lists and bibliographic fields, omitting abstract and keyword fields. Export-year differences for six revised arXiv papers are recorded separately from first-release years.

The [source manifest and key mapping](sources/bibtex-2026-11-04/README.md) document the export endpoints and fallback reasons. A `June` string definition supports the unquoted month token in one Crossref export without changing the entry's fields.

## Literature expansion through 2026-11-04

Added 114 records to the original 139-record catalog, including 45 publications or preprints selected under 2026, 33 under 2025, and 36 earlier omissions. Added research on persistent and compositional control, structured decoding, personalized values, multilingual and multi-turn constraints, human evaluation, and LLM-as-a-judge reliability. The cutoff is November 4, rather than the end of November.

The additions retain the manuscript's six method categories. Eighteen records concern diffusion-based control or its evaluation; model family is recorded with tags. Classification evidence and implications for the manuscript's autoregressive formulation are documented in [FRAMEWORK.md](FRAMEWORK.md). Search queries, source metadata and individual inclusion decisions are preserved in the [search record](searches/2026-11-04/protocol.md).

New entries retain complete author lists and source links. Institution information was verified for 113 additions; TWDT's institution field remains empty because the verified publisher preview did not establish it. Reading pages retain the existing year-grouped list format.

- Updated [Residual Memory Transformer](https://aclanthology.org/2024.findings-acl.62/) from its 2023 preprint to Findings of ACL 2024, with publication-era authors and institutions.
- Used verified formal versions for SynCode (TMLR 2025), CoDI-Eval (AAAI 2024), ParaGuide (AAAI 2024), XGrammar (MLSys 2025), XGrammar-2 (ACM CAIS 2026), and the applicable ACL, ICLR and NeurIPS publications.
- Retained DTPA/LaPA² as one renamed preprint record, dated by its first release. Recorded related-report overlap for UltraGen/ULTRABENCH and LINGCONV research/demo papers.
- Used PDF author order where arXiv HTML metadata disagreed with the current paper, including PID Steering and the LLM-as-a-Judge survey.
- Added [references.bib](references.bib) for additional citations and reused existing `latex/bib/` keys where available. The manuscript's LaTeX source was not changed in this update.

## 2026 November 4

Imported all 139 original README records into `catalog.csv`. The original section is preserved in [sources/readme-paper-list-original.md](sources/readme-paper-list-original.md). Category pages are generated from the catalog, with years and venue formatting separated consistently.

The following records were checked against primary sources. Category changes reflect the organizing framework used for this collection.

| Paper or record | Correction or classification decision | Primary source |
| --- | --- | --- |
| Parallel Refinements with BART | Corrected the publication year and venue from EMNLP 2020 to EMNLP 2021. | [ACL Anthology](https://aclanthology.org/2021.emnlp-main.681/) |
| Director | Expanded the venue to AACL-IJCNLP 2022. | [ACL Anthology](https://aclanthology.org/2022.aacl-main.39/) |
| Semantic Space Grounded Weighted Decoding | Moved from Retraining to Decoding-time Intervention because the abstract identifies a weighted decoding framework, DASC. | [ACL Anthology](https://aclanthology.org/2023.emnlp-main.817/) |
| Click | Corrected the venue from Findings of ACL 2024 to Findings of ACL 2023. | [ACL Anthology](https://aclanthology.org/2023.findings-acl.65/) |
| Evaluating, Understanding, and Improving Constrained Text Generation | Moved from Latent Space Manipulation to Evaluation and Benchmarks based on its evaluation focus and benchmark contribution. Kept the first arXiv year, 2023. | [arXiv](https://arxiv.org/abs/2310.16343) |
| Probability Density Estimation in the Latent Space | Corrected the venue from EMNLP 2023 to ACL 2023. | [ACL Anthology](https://aclanthology.org/2023.acl-long.704/) |
| GeDi | Corrected the venue to Findings of EMNLP 2021. | [ACL Anthology](https://aclanthology.org/2021.findings-emnlp.424/) |
| Sequentially Controlled Text Generation | Corrected the venue to Findings of EMNLP 2022. | [ACL Anthology](https://aclanthology.org/2022.findings-emnlp.509/) |
| First original Focused Prefix Tuning record | Restored the title Critic-Guided Decoding for Controlled Text Generation and its Findings of ACL venue, matching the original URL. Kept the separate FPT record. | [ACL Anthology](https://aclanthology.org/2023.findings-acl.281/) |
| Focused Prefix Tuning | Kept the entry linked to ACL 2023 Short Papers and verified its metadata. | [ACL Anthology](https://aclanthology.org/2023.acl-short.96/) |
| Score-based Progressive Editor | Corrected the publication year from 2023 to 2024. | [ACL Anthology](https://aclanthology.org/2024.acl-long.767/) |
| Exploring Controllable Text Generation Techniques | Corrected the year from 2023 to 2020 and replaced the unrelated ACM survey link with the COLING paper link. | [ACL Anthology](https://aclanthology.org/2020.coling-main.1/) |

Other records retain the original metadata with normalized spacing and venue labels, and remain marked `imported`. Matching BibTeX keys were linked to the existing repository bibliography where titles matched after punctuation and capitalization normalization.

### Author and affiliation metadata

Added ordered author lists to all catalog records, using the repository bibliography and primary publication pages. Reading lists show the first three authors, followed by et al. when needed; the catalog retains the full names. Author and institution sources are stored separately in `authors_source` and `affiliation_source`.

Normalized institution names from the original list and checked institution information for 22 records against primary sources. Other institution records retain the archived README as their source.

- Corrected Prefix-Tuning from UC Santa Barbara to [Stanford University](https://aclanthology.org/2021.acl-long.353.pdf).
- Replaced the researcher names in the GDC and kNN-LM institution fields with their publication-era institutions: [Cairo University and NAVER Labs Europe](https://arxiv.org/pdf/2012.11635), and [Stanford University and Facebook AI Research](https://arxiv.org/pdf/1911.00172).
- Replaced the FPT-derived institution attached to CriticControl with the institutions listed in its [paper](https://aclanthology.org/2023.findings-acl.281.pdf).
- Recovered ECCRG's institution and venue fields from the [publisher's author information](https://link.springer.com/chapter/10.1007/978-3-031-54528-3_7), correcting the original comma-separated record.
- Preserved DECIDER's original catalog title and used [arXiv v1](https://arxiv.org/pdf/2403.01954v1) for its author order and institution information.
- Expanded cooperating institutions for records including P-Tuning v2, CoCon, FreeCtrl, RAIN, TDPO, DuNST, InstructCMP, FPT, and DATG; each source is recorded in the catalog.
- Corrected author spelling and order in [InstructCMP](https://aclanthology.org/2024.findings-acl.532/) and [Lexical Complexity Controlled Sentence Generation](https://aclanthology.org/2023.ccl-1.56.pdf), and added cooperating institutions for the latter and [PCFG-based Natural Language Interface](https://aclanthology.org/2023.starsem-1.27.pdf).
