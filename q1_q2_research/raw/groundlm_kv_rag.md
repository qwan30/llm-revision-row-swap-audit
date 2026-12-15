[![ACL Logo](https://aclanthology.org/images/acl-logo.svg) ACL Anthology ](https://aclanthology.org/)
  * [About](https://aclanthology.org/2026.groundlm-1.38/)
    * [Announcements](https://aclanthology.org/posts/)
    * [Communication channels](https://aclanthology.org/faq/news/)
    * [Related work](https://aclanthology.org/faq/related-work/)
    * [Copyright](https://aclanthology.org/faq/copyright/)
    * * * *
    * [Credits](https://aclanthology.org/info/credits/)
    * [Volunteer](https://aclanthology.org/faq/volunteer/)
    * [Development](https://aclanthology.org/info/development/)
    * [Feedback](https://aclanthology.org/faq/feedback/)
  * [Using](https://aclanthology.org/2026.groundlm-1.38/)
    * [Author directory](https://aclanthology.org/people/)
    * [Citing papers](https://aclanthology.org/faq/bib/)
    * [Links in the Anthology](https://aclanthology.org/faq/linking/)
    * [Data access](https://aclanthology.org/faq/api/)
    * * * *
    * [All FAQs](https://aclanthology.org/faq/)
    * * * *
    * ###### Details
    * [Anthology identifiers](https://aclanthology.org/info/ids/)
    * [Names](https://aclanthology.org/info/names/)
    * [ORCID iDs](https://aclanthology.org/info/orcid/)
    * [DOIs](https://aclanthology.org/faq/doi/)
    * [Verified authors](https://aclanthology.org/info/verification/)
  * [Contributions](https://aclanthology.org/2026.groundlm-1.38/)
    * [Submissions](https://aclanthology.org/info/contrib/)
    * [Corrections](https://aclanthology.org/info/corrections/)
    * [Maintain author pages](https://aclanthology.org/info/author-pages/)
    * [Attachments](https://aclanthology.org/faq/attachments/)
  * [GitHub](https://github.com/acl-org/acl-anthology/)


## [Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation](https://aclanthology.org/2026.groundlm-1.38.pdf)
[Atta UL Asad](https://aclanthology.org/people/atta-ul-asad/unverified/), [Ahsan Bilal](https://aclanthology.org/people/ahsan-bilal/), [Muhammad Ali](https://aclanthology.org/people/muhammad-ali/unverified/), [Muhammad Haseeb](https://aclanthology.org/people/muhammad-haseeb/unverified/), [Dean F. Hougen](https://aclanthology.org/people/dean-f-hougen/)
##### Correct Metadata for 
Use this form to create a GitHub issue with structured data describing the correction. You will need a GitHub account. Once you create that issue, the correction will be reviewed by a staff member.
⚠️ Mobile Users: Submitting this form to create a new issue will only work with github.com, not the GitHub Mobile app.
**Important** : The Anthology treat PDFs as authoritative. Please use this form only to correct data that is out of line with the PDF. See [our corrections guidelines](https://aclanthology.org/info/corrections/) if you need to change the PDF.
Title Adjust the title. Retain tags such as <fixed-case>.
Authors Adjust author names and order to match the PDF.Add Author
Abstract Correct abstract if needed. Retain XML formatting tags such as <tex-math>. You may use <b>...</b> for **bold** , <i>...</i> for _italic_ , <u>...</u> for _underline_ , <sc>...</sc> for small-caps, <tt>...<tt> for `typewriter text`, <url>...</url> for URLs, <a href=...> for hyperlinks, and <par/> for paragraph breaks.
Verification against PDF Ensure that the new title/authors match the snapshot below. (If there is no snapshot or it is too small, consult [the PDF](https://aclanthology.org/2026.groundlm-1.38/).)
[![](https://aclanthology.org/2026.groundlm-1.38/)](https://aclanthology.org/2026.groundlm-1.38/)
Authors concatenated from the text boxes above:
ALL author names match the snapshot above—including middle initials, hyphens, and accents.
Create GitHub issue for staff review
* * *
##### Abstract
Retrieval-augmented generation (RAG) systems can precompute and store key-value (KV) caches of retrieved documents to avoid re-encoding the same context for every query. Quantizing these offline caches reduces storage cost, but existing work largely evaluates compression through accuracy alone and does not ask whether the generated answers remain faithful to the retrieved evidence. This distinction is important because a model can preserve the correct answer string while weakening its grounding in the provided context. We audit Qwen2.5-7B-Instruct under BF16, INT8, and INT4 offline KV-cache settings on RGB and HotpotQA, measuring both answer accuracy and faithfulness using a hallucination detector, NLI entailment, and an LLM judge. INT8 is nearly lossless across accuracy and faithfulness metrics. In contrast, INT4 reduces accuracy and, more critically, degrades faithfulness even on examples where the answer remains factually correct: over 90% of faithfulness flips are negative. The degradation increases under noisier retrieval and larger retrieval depth. These results show that compressed RAG systems cannot be validated by EM or F1 alone; faithfulness must be audited before low-bit offline KV caches are deployed. 

Anthology ID:
    2026.groundlm-1.38 

Volume:
    [Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently (GroundLM 2026)](https://aclanthology.org/volumes/2026.groundlm-1/) 

Month:
    October 

Year:
    2026 

Address:
    Budapest, Hungary 

Editors:
     [Yimu Wang](https://aclanthology.org/people/yimu-wang/), [Yee Man Choi](https://aclanthology.org/people/yee-man-choi/), [Di Wu](https://aclanthology.org/people/di-wu/unverified/), [Siqi Ouyang](https://aclanthology.org/people/siqi-ouyang/), [Mozhgan Nasr Azadani](https://aclanthology.org/people/mozhgan-nasr-azadani/), [Yi R. (May) Fung](https://aclanthology.org/people/yi-r-may-fung/unverified/) 

Venues:
     [GroundLM](https://aclanthology.org/venues/groundlm/ "Workshop on Grounding Language Models: Learning Faithfully and Efficiently") | [WS](https://aclanthology.org/venues/ws/ "Other Workshops and Events") 

SIG:


Publisher:
    Association for Computational Linguistics 

Note:


Pages:
    472–479 

Language:


URL:
    <https://aclanthology.org/2026.groundlm-1.38/> 

DOI:
    [10.18653/2026.groundlm-1.38](https://doi.org/10.18653/2026.groundlm-1.38 "To the current version of the paper by DOI") 

Bibkey:
    asad-etal-2026-faithfulness 

Cite (ACL):
    Atta UL Asad, Ahsan Bilal, Muhammad Ali, Muhammad Haseeb, and Dean F. Hougen. 2026. [Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation](https://aclanthology.org/2026.groundlm-1.38/). In _Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently (GroundLM 2026)_ , pages 472–479, Budapest, Hungary. Association for Computational Linguistics. 

Cite (Informal):
    [Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation](https://aclanthology.org/2026.groundlm-1.38/) (Asad et al., GroundLM 2026) 

Copy Citation:
     BibTeX Markdown MODS XML Endnote More options… 

PDF:
    <https://aclanthology.org/2026.groundlm-1.38.pdf>
[PDF ](https://aclanthology.org/2026.groundlm-1.38.pdf "Open PDF of 'Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation'")[Cite ](https://aclanthology.org/2026.groundlm-1.38/ "Open dialog for exporting citations")[Search ](https://www.semanticscholar.org/search?+q=Faithfulness+Is+Not+Free%3A+Auditing+Offline+KV-Cache+Quantization+in+Retrieval-Augmented+Generation "Search for 'Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation' on Semantic Scholar")[ Fix data](https://aclanthology.org/2026.groundlm-1.38/ "Correct problems with title, author list, and abstract")
* * *
##### Export citation
  * [BibTeX](https://aclanthology.org/2026.groundlm-1.38/#citeBibtex)
  * [MODS XML](https://aclanthology.org/2026.groundlm-1.38/#citeMods)
  * [Endnote](https://aclanthology.org/2026.groundlm-1.38/#citeEndnote)
  * [Preformatted](https://aclanthology.org/2026.groundlm-1.38/#citeMarkdown)



```
@inproceedings{asad-etal-2026-faithfulness,
    title = "Faithfulness Is Not Free: Auditing Offline {KV}-Cache Quantization in Retrieval-Augmented Generation",
    author = "Asad, Atta UL  and
      Bilal, Ahsan  and
      Ali, Muhammad  and
      Haseeb, Muhammad  and
      Hougen, Dean F.",
    editor = "Wang, Yimu  and
      Choi, Yee Man  and
      Wu, Di  and
      Ouyang, Siqi  and
      Azadani, Mozhgan Nasr  and
      Fung, Yi R. (May)",
    booktitle = "Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently ({G}round{LM} 2026)",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.groundlm-1.38/",
    doi = "10.18653/2026.groundlm-1.38",
    pages = "472--479",
    ISBN = "979-8-89176-478-1",
    abstract = "Retrieval-augmented generation (RAG) systems can precompute and store key-value (KV) caches of retrieved documents to avoid re-encoding the same context for every query. Quantizing these offline caches reduces storage cost, but existing work largely evaluates compression through accuracy alone and does not ask whether the generated answers remain faithful to the retrieved evidence. This distinction is important because a model can preserve the correct answer string while weakening its grounding in the provided context. We audit Qwen2.5-7B-Instruct under BF16, INT8, and INT4 offline KV-cache settings on RGB and HotpotQA, measuring both answer accuracy and faithfulness using a hallucination detector, NLI entailment, and an LLM judge. INT8 is nearly lossless across accuracy and faithfulness metrics. In contrast, INT4 reduces accuracy and, more critically, degrades faithfulness even on examples where the answer remains factually correct: over 90{\%} of faithfulness flips are negative. The degradation increases under noisier retrieval and larger retrieval depth. These results show that compressed RAG systems cannot be validated by EM or F1 alone; faithfulness must be audited before low-bit offline KV caches are deployed."
}
```

Download as File Copy to Clipboard

```
<?xml version="1.0" encoding="UTF-8"?>
<modsCollection xmlns="http://www.loc.gov/mods/v3">
<mods ID="asad-etal-2026-faithfulness">
    <titleInfo>
        <title>Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation</title>
    </titleInfo>
    <name type="personal">
        <namePart type="given">Atta</namePart>
        <namePart type="given">UL</namePart>
        <namePart type="family">Asad</namePart>
        <role>
            <roleTerm authority="marcrelator" type="text">author</roleTerm>
        </role>
    </name>
    <name type="personal">
        <namePart type="given">Ahsan</namePart>
        <namePart type="family">Bilal</namePart>
        <role>
            <roleTerm authority="marcrelator" type="text">author</roleTerm>
        </role>
    </name>
    <name type="personal">
        <namePart type="given">Muhammad</namePart>
        <namePart type="family">Ali</namePart>
        <role>
            <roleTerm authority="marcrelator" type="text">author</roleTerm>
        </role>
    </name>
    <name type="personal">
        <namePart type="given">Muhammad</namePart>
        <namePart type="family">Haseeb</namePart>
        <role>
            <roleTerm authority="marcrelator" type="text">author</roleTerm>
        </role>
    </name>
    <name type="personal">
        <namePart type="given">Dean</namePart>
        <namePart type="given">F</namePart>
        <namePart type="family">Hougen</namePart>
        <role>
            <roleTerm authority="marcrelator" type="text">author</roleTerm>
        </role>
    </name>
    <originInfo>
        <dateIssued>2026-10</dateIssued>
    </originInfo>
    <typeOfResource>text</typeOfResource>
    <relatedItem type="host">
        <titleInfo>
            <title>Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently (GroundLM 2026)</title>
        </titleInfo>
        <name type="personal">
            <namePart type="given">Yimu</namePart>
            <namePart type="family">Wang</namePart>
            <role>
                <roleTerm authority="marcrelator" type="text">editor</roleTerm>
            </role>
        </name>
        <name type="personal">
            <namePart type="given">Yee</namePart>
            <namePart type="given">Man</namePart>
            <namePart type="family">Choi</namePart>
            <role>
                <roleTerm authority="marcrelator" type="text">editor</roleTerm>
            </role>
        </name>
        <name type="personal">
            <namePart type="given">Di</namePart>
            <namePart type="family">Wu</namePart>
            <role>
                <roleTerm authority="marcrelator" type="text">editor</roleTerm>
            </role>
        </name>
        <name type="personal">
            <namePart type="given">Siqi</namePart>
            <namePart type="family">Ouyang</namePart>
            <role>
                <roleTerm authority="marcrelator" type="text">editor</roleTerm>
            </role>
        </name>
        <name type="personal">
            <namePart type="given">Mozhgan</namePart>
            <namePart type="given">Nasr</namePart>
            <namePart type="family">Azadani</namePart>
            <role>
                <roleTerm authority="marcrelator" type="text">editor</roleTerm>
            </role>
        </name>
        <name type="personal">
            <namePart type="given">Yi</namePart>
            <namePart type="given">R</namePart>
            <namePart type="given">(May)</namePart>
            <namePart type="family">Fung</namePart>
            <role>
                <roleTerm authority="marcrelator" type="text">editor</roleTerm>
            </role>
        </name>
        <originInfo>
            <publisher>Association for Computational Linguistics</publisher>
            <place>
                <placeTerm type="text">Budapest, Hungary</placeTerm>
            </place>
        </originInfo>
        <genre authority="marcgt">conference publication</genre>
        <identifier type="isbn">979-8-89176-478-1</identifier>
    </relatedItem>
    <abstract>Retrieval-augmented generation (RAG) systems can precompute and store key-value (KV) caches of retrieved documents to avoid re-encoding the same context for every query. Quantizing these offline caches reduces storage cost, but existing work largely evaluates compression through accuracy alone and does not ask whether the generated answers remain faithful to the retrieved evidence. This distinction is important because a model can preserve the correct answer string while weakening its grounding in the provided context. We audit Qwen2.5-7B-Instruct under BF16, INT8, and INT4 offline KV-cache settings on RGB and HotpotQA, measuring both answer accuracy and faithfulness using a hallucination detector, NLI entailment, and an LLM judge. INT8 is nearly lossless across accuracy and faithfulness metrics. In contrast, INT4 reduces accuracy and, more critically, degrades faithfulness even on examples where the answer remains factually correct: over 90% of faithfulness flips are negative. The degradation increases under noisier retrieval and larger retrieval depth. These results show that compressed RAG systems cannot be validated by EM or F1 alone; faithfulness must be audited before low-bit offline KV caches are deployed.</abstract>
    <identifier type="citekey">asad-etal-2026-faithfulness</identifier>
    <identifier type="doi">10.18653/2026.groundlm-1.38</identifier>
    <location>
        <url>https://aclanthology.org/2026.groundlm-1.38/</url>
    </location>
    <part>
        <date>2026-10</date>
        <extent unit="page">
            <start>472</start>
            <end>479</end>
        </extent>
    </part>
</mods>
</modsCollection>

```

Download as File Copy to Clipboard

```
%0 Conference Proceedings
%T Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation
%A Asad, Atta UL
%A Bilal, Ahsan
%A Ali, Muhammad
%A Haseeb, Muhammad
%A Hougen, Dean F.
%Y Wang, Yimu
%Y Choi, Yee Man
%Y Wu, Di
%Y Ouyang, Siqi
%Y Azadani, Mozhgan Nasr
%Y Fung, Yi R. (May)
%S Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently (GroundLM 2026)
%D 2026
%8 October
%I Association for Computational Linguistics
%C Budapest, Hungary
%@ 979-8-89176-478-1
%F asad-etal-2026-faithfulness
%X Retrieval-augmented generation (RAG) systems can precompute and store key-value (KV) caches of retrieved documents to avoid re-encoding the same context for every query. Quantizing these offline caches reduces storage cost, but existing work largely evaluates compression through accuracy alone and does not ask whether the generated answers remain faithful to the retrieved evidence. This distinction is important because a model can preserve the correct answer string while weakening its grounding in the provided context. We audit Qwen2.5-7B-Instruct under BF16, INT8, and INT4 offline KV-cache settings on RGB and HotpotQA, measuring both answer accuracy and faithfulness using a hallucination detector, NLI entailment, and an LLM judge. INT8 is nearly lossless across accuracy and faithfulness metrics. In contrast, INT4 reduces accuracy and, more critically, degrades faithfulness even on examples where the answer remains factually correct: over 90% of faithfulness flips are negative. The degradation increases under noisier retrieval and larger retrieval depth. These results show that compressed RAG systems cannot be validated by EM or F1 alone; faithfulness must be audited before low-bit offline KV caches are deployed.
%R 10.18653/2026.groundlm-1.38
%U https://aclanthology.org/2026.groundlm-1.38/
%U https://doi.org/10.18653/2026.groundlm-1.38
%P 472-479
```

Download as File Copy to Clipboard
##### Markdown (Informal)
[Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation](https://aclanthology.org/2026.groundlm-1.38/) (Asad et al., GroundLM 2026)
  * [Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation](https://aclanthology.org/2026.groundlm-1.38/) (Asad et al., GroundLM 2026)


##### ACL
  * Atta UL Asad, Ahsan Bilal, Muhammad Ali, Muhammad Haseeb, and Dean F. Hougen. 2026. [Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation](https://aclanthology.org/2026.groundlm-1.38/). In _Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently (GroundLM 2026)_ , pages 472–479, Budapest, Hungary. Association for Computational Linguistics.


Copy Markdown to Clipboard Copy ACL to Clipboard
[![Creative Commons License](https://i.creativecommons.org/l/by/4.0/88x31.png)](http://creativecommons.org/licenses/by/4.0/) ACL materials are Copyright © 1963–2026 ACL; other materials are copyrighted by their respective copyright holders. Materials prior to 2016 here are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 3.0 International License](https://creativecommons.org/licenses/by-nc-sa/3.0/). Permission is granted to make copies for the purposes of teaching and research. Materials published in or after 2016 are licensed on a [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
The ACL Anthology is managed and built by the [ACL Anthology team](https://aclanthology.org/info/credits/) of volunteers.
_Site last built on 29 November 2026 at 14:20 UTC with[commit cbf1d98](https://github.com/acl-org/acl-anthology/tree/cbf1d983e2da83d2d5c01cca16a92f329a789aef)._
